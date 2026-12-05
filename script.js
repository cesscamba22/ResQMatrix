const MAX_STEPS = 256;
const MAX_CELLS = 64;

const rowsSelect = document.getElementById("rowsSelect");
const colsSelect = document.getElementById("colsSelect");
const matrixInput = document.getElementById("matrixInput");
const solveBtn = document.getElementById("solveBtn");
const clearBtn = document.getElementById("clearBtn");
const errorMessage = document.getElementById("errorMessage");
const emptyState = document.getElementById("emptyState");
const solutionArea = document.getElementById("solutionArea");
const statusPill = document.getElementById("statusPill");

let solution = null;
let currentStep = 0;

function buildInputGrid() {
  const rows = Number(rowsSelect.value);
  const cols = Number(colsSelect.value);
  matrixInput.innerHTML = "";

  for (let r = 0; r < rows; r++) {
    const row = document.createElement("div");
    row.className = "matrix-row";
    for (let c = 0; c < cols; c++) {
      const input = document.createElement("input");
      input.className = "matrix-cell";
      input.type = "number";
      input.step = "any";
      input.inputMode = "decimal";
      input.value = (r === c) ? "1" : "0";
      input.setAttribute("aria-label", `Row ${r + 1}, column ${c + 1}`);
      input.addEventListener("input", validateInputs);
      row.appendChild(input);
    }
    matrixInput.appendChild(row);
  }
  validateInputs();
  resetSolution();
}

function getMatrixFromInputs() {
  const rows = Number(rowsSelect.value);
  const cols = Number(colsSelect.value);
  const inputs = [...matrixInput.querySelectorAll("input")];
  const values = inputs.map(input => input.value.trim());

  if (values.some(value => value === "")) {
    throw new Error("Please fill in every matrix entry.");
  }

  const numbers = values.map(Number);
  if (numbers.some(value => !Number.isFinite(value))) {
    throw new Error("Please enter valid finite numbers only.");
  }

  const matrix = [];
  for (let r = 0; r < rows; r++) {
    matrix.push(numbers.slice(r * cols, (r + 1) * cols));
  }
  return matrix;
}

function validateInputs() {
  try {
    getMatrixFromInputs();
    solveBtn.disabled = !window.resqWasmReady;
    errorMessage.textContent = window.resqWasmReady ? "" : "Loading the C calculation engine…";
  } catch (error) {
    solveBtn.disabled = true;
    errorMessage.textContent = error.message;
  }
}

function resetSolution() {
  solution = null;
  currentStep = 0;
  emptyState.classList.remove("hidden");
  solutionArea.classList.add("hidden");
  statusPill.textContent = "Waiting for input";
  statusPill.classList.remove("ready");
}

function allocate(bytes) {
  const pointer = Module._malloc(bytes);
  if (!pointer) throw new Error("Unable to allocate WebAssembly memory.");
  return pointer;
}

function calculateWithC(matrix) {
  const rows = matrix.length;
  const cols = matrix[0].length;
  const flat = matrix.flat();

  const inputPtr = allocate(flat.length * Float64Array.BYTES_PER_ELEMENT);
  const snapshotsPtr = allocate(MAX_STEPS * MAX_CELLS * Float64Array.BYTES_PER_ELEMENT);
  const typesPtr = allocate(MAX_STEPS * Int32Array.BYTES_PER_ELEMENT);
  const row1Ptr = allocate(MAX_STEPS * Int32Array.BYTES_PER_ELEMENT);
  const row2Ptr = allocate(MAX_STEPS * Int32Array.BYTES_PER_ELEMENT);
  const alphasPtr = allocate(MAX_STEPS * Float64Array.BYTES_PER_ELEMENT);
  const pivotRowsPtr = allocate(MAX_STEPS * Int32Array.BYTES_PER_ELEMENT);
  const pivotColsPtr = allocate(MAX_STEPS * Int32Array.BYTES_PER_ELEMENT);
  const rankPtr = allocate(Int32Array.BYTES_PER_ELEMENT);
  const pivotListPtr = allocate(8 * Int32Array.BYTES_PER_ELEMENT);

  try {
    Module.HEAPF64.set(flat, inputPtr / 8);

    const stepCount = Module._compute_rref(
      inputPtr, rows, cols, snapshotsPtr, typesPtr, row1Ptr, row2Ptr,
      alphasPtr, pivotRowsPtr, pivotColsPtr, rankPtr, pivotListPtr
    );

    if (stepCount < 0) {
      throw new Error("The C calculation engine could not process this matrix.");
    }

    const snapshots = Module.HEAPF64.slice(
      snapshotsPtr / 8, snapshotsPtr / 8 + MAX_STEPS * MAX_CELLS
    );
    const types = Module.HEAP32.slice(typesPtr / 4, typesPtr / 4 + stepCount);
    const row1 = Module.HEAP32.slice(row1Ptr / 4, row1Ptr / 4 + stepCount);
    const row2 = Module.HEAP32.slice(row2Ptr / 4, row2Ptr / 4 + stepCount);
    const alphas = Module.HEAPF64.slice(alphasPtr / 8, alphasPtr / 8 + stepCount);
    const pivotRows = Module.HEAP32.slice(pivotRowsPtr / 4, pivotRowsPtr / 4 + stepCount);
    const pivotCols = Module.HEAP32.slice(pivotColsPtr / 4, pivotColsPtr / 4 + stepCount);
    const rank = Module.HEAP32[rankPtr / 4];
    const pivotList = Module.HEAP32.slice(pivotListPtr / 4, pivotListPtr / 4 + rank);

    return { rows, cols, stepCount, snapshots, types, row1, row2, alphas,
             pivotRows, pivotCols, rank, pivotList, original: matrix };
  } finally {
    [inputPtr, snapshotsPtr, typesPtr, row1Ptr, row2Ptr, alphasPtr,
     pivotRowsPtr, pivotColsPtr, rankPtr, pivotListPtr].forEach(Module._free);
  }
}

function formatNumber(value) {
  if (Math.abs(value) < 1e-10) return "0";
  if (Math.abs(value - Math.round(value)) < 1e-9) return String(Math.round(value));
  return Number(value.toFixed(6)).toString();
}

function matrixForStep(step) {
  if (step === 0) return solution.original;
  const offset = (step - 1) * MAX_CELLS;
  const matrix = [];
  for (let r = 0; r < solution.rows; r++) {
    matrix.push([]);
    for (let c = 0; c < solution.cols; c++) {
      matrix[r].push(solution.snapshots[offset + r * 8 + c]);
    }
  }
  return matrix;
}

function operationInfo(step) {
  if (step === 0) {
    return { title: "Initial Matrix", type: "START",
      description: "This is your original matrix. Select Next step to begin the row-reduction process." };
  }

  const i = step - 1;
  const type = solution.types[i];
  const r1 = solution.row1[i] + 1;
  const r2 = solution.row2[i] + 1;
  const alpha = formatNumber(solution.alphas[i]);

  if (type === 1) return {
    title: `Swap Row ${r1} and Row ${r2}`, type: "TYPE I",
    description: `Interchange R${r1} and R${r2} to move a useful nonzero pivot into position.`
  };
  if (type === 2) return {
    title: `Multiply Row ${r1} by ${alpha}`, type: "TYPE II",
    description: `Scale every entry in R${r1} by ${alpha} so the leading pivot becomes 1.`
  };
  return {
    title: `Replace Row ${r1}`, type: "TYPE III",
    description: `Apply R${r1} ← R${r1} + (${alpha})R${r2} to eliminate an entry in the pivot column.`
  };
}

function renderMatrix(matrix, step) {
  const pivotSet = new Set();
  if (step > 0) {
    const idx = step - 1;
    pivotSet.add(`${solution.pivotRows[idx]},${solution.pivotCols[idx]}`);
  } else if (solution.rank > 0) {
    pivotSet.add("0,0");
  }

  const table = document.createElement("table");
  table.className = "matrix-table";
  const body = document.createElement("tbody");

  matrix.forEach((row, r) => {
    const tr = document.createElement("tr");
    row.forEach((value, c) => {
      const td = document.createElement("td");
      td.textContent = formatNumber(value);
      if (pivotSet.has(`${r},${c}`)) td.classList.add("pivot");
      tr.appendChild(td);
    });
    body.appendChild(tr);
  });

  table.appendChild(body);
  const display = document.getElementById("matrixDisplay");
  display.innerHTML = "";
  display.appendChild(table);
}

function renderMetrics() {
  const pivotNames = solution.pivotList.map(c => `C${c + 1}`);
  const freeNames = Array.from({ length: solution.cols }, (_, c) => c)
    .filter(c => !solution.pivotList.includes(c)).map(c => `C${c + 1}`);

  const metrics = document.getElementById("metrics");
  metrics.innerHTML = `
    <div class="metric"><span>MATRIX RANK</span><strong class="blue">${solution.rank}</strong></div>
    <div class="metric"><span>PIVOT COLUMNS</span><strong>${pivotNames.join(", ") || "None"}</strong></div>
    <div class="metric"><span>FREE COLUMNS</span><strong>${freeNames.join(", ") || "None"}</strong></div>`;
  metrics.classList.remove("hidden");
}

function renderStep() {
  const info = operationInfo(currentStep);
  document.getElementById("stepCounter").textContent =
    currentStep === 0 ? "START" : `STEP ${currentStep} OF ${solution.stepCount}`;
  document.getElementById("stepTitle").textContent = info.title;
  document.getElementById("operationType").textContent = info.type;
  document.getElementById("stepDescription").textContent = info.description;
  renderMatrix(matrixForStep(currentStep), currentStep);

  const isFinal = currentStep === solution.stepCount;
  document.getElementById("prevBtn").disabled = currentStep === 0;
  document.getElementById("nextBtn").disabled = isFinal;
  document.getElementById("nextBtn").textContent = isFinal ? "Completed ✓" : "Next step →";
  document.getElementById("progressBar").style.width =
    `${solution.stepCount === 0 ? 100 : (currentStep / solution.stepCount) * 100}%`;

  const metrics = document.getElementById("metrics");
  if (isFinal) renderMetrics();
  else metrics.classList.add("hidden");

  if (isFinal) {
    document.getElementById("stepTitle").textContent = "Reduced Row Echelon Form";
    document.getElementById("stepDescription").textContent =
      "The matrix is now in RREF. Each pivot is 1 and is the only nonzero entry in its column.";
    document.getElementById("operationType").textContent = "FINAL RREF";
  }
}

function solve() {
  errorMessage.textContent = "";
  try {
    if (!window.resqWasmReady) throw new Error("The C engine is still loading. Please try again.");
    const matrix = getMatrixFromInputs();
    solution = calculateWithC(matrix);
    currentStep = 0;
    emptyState.classList.add("hidden");
    solutionArea.classList.remove("hidden");
    statusPill.textContent = "Solution ready";
    statusPill.classList.add("ready");
    renderStep();
  } catch (error) {
    errorMessage.textContent = error.message || "Something went wrong.";
  }
}

rowsSelect.addEventListener("change", buildInputGrid);
colsSelect.addEventListener("change", buildInputGrid);
clearBtn.addEventListener("click", () => {
  matrixInput.querySelectorAll("input").forEach(input => input.value = "");
  validateInputs();
});
solveBtn.addEventListener("click", solve);
document.getElementById("prevBtn").addEventListener("click", () => {
  if (currentStep > 0) { currentStep--; renderStep(); }
});
document.getElementById("nextBtn").addEventListener("click", () => {
  if (solution && currentStep < solution.stepCount) { currentStep++; renderStep(); }
});
window.addEventListener("resq-wasm-ready", validateInputs);

buildInputGrid();
if (window.resqWasmReady) validateInputs();
