const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const predictionsDiv = document.getElementById('predictions');
const previewImg = document.getElementById('preview');
const pauseBtn = document.getElementById('pause-btn');

const SIZE = 280;
const LINE_WIDTH = 14;
const N_PRED = 5;

let isDrawing = false;
let paused = false;
let dirty = false;
let inFlight = false;

// init canvas
ctx.fillStyle = 'white';
ctx.fillRect(0, 0, SIZE, SIZE);
ctx.lineCap = 'round';
ctx.lineJoin = 'round';
ctx.strokeStyle = 'black';
ctx.lineWidth = LINE_WIDTH;

// lignes de prédictions
for (let i = 0; i < N_PRED; i++) {
    const row = document.createElement('div');
    row.className = 'pred-row' + (i === 0 ? ' best' : '');
    row.innerHTML = `
        <div class="pred-char" id="char-${i}">·</div>
        <div class="pred-info">
            <div class="pred-bar-bg"><div class="pred-bar" id="bar-${i}" style="width: 0%"></div></div>
            <div class="pred-details" id="details-${i}"></div>
        </div>
        <div class="pred-value" id="val-${i}">0%</div>
    `;
    predictionsDiv.appendChild(row);
}

canvas.addEventListener('pointerdown', (e) => {
    isDrawing = true;
    const [x, y] = pos(e);
    ctx.beginPath();
    ctx.moveTo(x, y);
    ctx.lineTo(x, y);
    ctx.stroke();
    dirty = true;
});
canvas.addEventListener('pointermove', (e) => {
    if (!isDrawing) return;
    const [x, y] = pos(e);
    ctx.lineTo(x, y);
    ctx.stroke();
    dirty = true;
});
['pointerup', 'pointerleave'].forEach(ev => canvas.addEventListener(ev, () => { isDrawing = false; }));

function pos(e) {
    const rect = canvas.getBoundingClientRect();
    return [e.clientX - rect.left, e.clientY - rect.top];
}

function clearCanvas() {
    ctx.fillStyle = 'white';
    ctx.fillRect(0, 0, SIZE, SIZE);
    dirty = false;
    showEmpty();
}

function togglePause() {
    paused = !paused;
    pauseBtn.textContent = paused ? 'Reprendre' : 'Pause';
    if (!paused) dirty = true;
}

async function predict() {
    if (paused || !dirty || inFlight) return;
    dirty = false;
    inFlight = true;
    try {
        const res = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ image: canvas.toDataURL('image/png') }),
        });
        const data = await res.json();
        if (data.empty) showEmpty();
        else showPredictions(data.predictions, data.preview);
    } catch (err) {
        console.error('Erreur de prédiction :', err);
    } finally {
        inFlight = false;
    }
}

function showPredictions(preds, preview) {
    previewImg.src = preview;
    preds.forEach((p, i) => {
        const pct = (p.prob * 100).toFixed(1);
        document.getElementById(`char-${i}`).textContent = p.char;
        document.getElementById(`bar-${i}`).style.width = pct + '%';
        document.getElementById(`val-${i}`).textContent = pct + '%';
        document.getElementById(`details-${i}`).textContent = `${p.jamo.join(' + ')}  ·  ${p.roman}`;
    });
}

function showEmpty() {
    previewImg.removeAttribute('src');
    for (let i = 0; i < N_PRED; i++) {
        document.getElementById(`char-${i}`).textContent = '·';
        document.getElementById(`bar-${i}`).style.width = '0%';
        document.getElementById(`val-${i}`).textContent = '0%';
        document.getElementById(`details-${i}`).textContent = '';
    }
}

setInterval(predict, 500);
