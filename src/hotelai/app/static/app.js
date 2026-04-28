const overlay = () => document.getElementById('overlay');

const overlayEl   = () => document.getElementById('overlay');
const loaderImgEl = () => document.getElementById('loader-img');
const pick = (arr) => arr[Math.floor(Math.random() * arr.length)];

const showOverlay = () => {
  const images = (window.LOADER_IMAGES || []).slice();
  const chosen = images.length ? pick(images) : null;

  const img = loaderImgEl();
  if (img && chosen) {
    // Restart GIF by replacing the node (no cache-buster needed)
    const clone = img.cloneNode(true);
    clone.id = img.id;       // preserve id
    clone.src = chosen;      // EXACT URL (matches preload)
    img.replaceWith(clone);
  }
  overlayEl().classList.remove('d-none');
};

const hideOverlay = () => overlay().classList.add('d-none');

const badgeForStars = (n) => {
  if (!n || n < 1 || n > 5) return '<span class="badge text-bg-secondary">N/A</span>';
  return `<span class="badge badge-star-${n} ms-1">${n} ★</span>`;
};

const renderResult = (root, payload) => {
  const { review_text, original_stars, predicted_stars, topics, aspects } = payload;

  const topicBlocks = `
    <div class="row g-3">
      <div class="col-md-4">
        <div class="p-3 bg-light rounded card-section">
          <div class="fw-semibold text-primary mb-1">Overall Topic</div>
          <div>${topics.overall || '—'}</div>
        </div>
      </div>
      <div class="col-md-4">
        <div class="p-3 bg-light rounded card-section">
          <div class="fw-semibold text-success mb-1">Positive Topic</div>
          <div>${topics.positive || '—'}</div>
        </div>
      </div>
      <div class="col-md-4">
        <div class="p-3 bg-light rounded card-section">
          <div class="fw-semibold text-danger mb-1">Negative Topic</div>
          <div>${topics.negative || '—'}</div>
        </div>
      </div>
    </div>`;

  const aspectsTable = (aspects || []).map(a => {
    const sents = (a.sentences || []).map(s => `<div>• ${s}</div>`).join('');
    const tags = (a.topics || []).join(', ');
    return `
      <tr>
        <td class="fw-semibold align-top" style="width: 15%">${a.aspect}</td>
        <td class="align-top">${sents || '<span class="text-muted">—</span>'}</td>
        <td class="text-nowrap align-top" style="width: 12%">${badgeForStars(a.score)}</td>
        <td class="align-top" style="width: 28%">${tags || '<span class="text-muted">—</span>'}</td>
      </tr>`;
  }).join('');

  root.innerHTML = `
    <div class="card shadow-sm">
      <div class="card-body">
        <h5 class="card-title mb-3">Results</h5>

        <div class="mb-3">
          <div class="fw-semibold">Review Text</div>
          <pre class="mt-2 p-3 bg-light rounded" style="white-space: pre-wrap;">${review_text || '—'}</pre>
        </div>

        <div class="mb-3">
          <div class="fw-semibold">Stars</div>
          <div class="mt-2">
            <span class="me-2">Original:</span>${original_stars ? badgeForStars(original_stars) : '<span class="badge text-bg-secondary">N/A</span>'}
            <span class="ms-4 me-2">Predicted:</span>${badgeForStars(predicted_stars)}
          </div>
        </div>

        ${topicBlocks}

        <div class="mt-4">
          <div class="fw-semibold mb-2">Aspect Analysis</div>
          <div class="table-responsive">
            <table class="table table-sm align-middle">
              <thead>
                <tr>
                  <th>Aspect</th>
                  <th>Sentences</th>
                  <th>Score</th>
                  <th>Tags</th>
                </tr>
              </thead>
              <tbody>${aspectsTable}</tbody>
            </table>
          </div>
        </div>
      </div>
    </div>`;
};

// -------- Analyse page logic --------
const mountAnalyse = async () => {
  const stateSel = document.getElementById('sel-state');
  const citySel  = document.getElementById('sel-city');
  const hotelSel = document.getElementById('sel-hotel');
  const revSel   = document.getElementById('sel-review');
  const form     = document.getElementById('analyse-form');
  const resultEl = document.getElementById('result');

  if (!form) return; // not on this page

  const fillOptions = (sel, items, placeholder='Select...') => {
    sel.innerHTML = '';
    const opt = document.createElement('option');
    opt.value = '';
    opt.textContent = placeholder;
    sel.appendChild(opt);
    for (const v of items) {
      const o = document.createElement('option');
      o.value = v; o.textContent = v;
      sel.appendChild(o);
    }
  };

  // fetch states
  const statesRes = await fetch('/api/states'); const states = (await statesRes.json()).states;
  fillOptions(stateSel, states, 'Select state');
  citySel.disabled = hotelSel.disabled = revSel.disabled = true;

  stateSel.addEventListener('change', async () => {
    const state = stateSel.value; resultEl.innerHTML = '';
    if (!state) { fillOptions(citySel, []); fillOptions(hotelSel, []); fillOptions(revSel, []); citySel.disabled = hotelSel.disabled = revSel.disabled = true; return; }
    const r = await fetch(`/api/cities?state=${encodeURIComponent(state)}`); const cities = (await r.json()).cities;
    fillOptions(citySel, cities, 'Select city'); citySel.disabled = false;
    fillOptions(hotelSel, []); fillOptions(revSel, []); hotelSel.disabled = revSel.disabled = true;
  });

  citySel.addEventListener('change', async () => {
    const s = stateSel.value, c = citySel.value; resultEl.innerHTML = '';
    if (!s || !c) return;
    const r = await fetch(`/api/hotels?state=${encodeURIComponent(s)}&city=${encodeURIComponent(c)}`);
    const hotels = (await r.json()).hotels;
    fillOptions(hotelSel, hotels, 'Select hotel'); hotelSel.disabled = false;
    fillOptions(revSel, []); revSel.disabled = true;
  });

  hotelSel.addEventListener('change', async () => {
    const s = stateSel.value, c = citySel.value, h = hotelSel.value; resultEl.innerHTML = '';
    if (!s || !c || !h) return;
    const r = await fetch(`/api/reviews?state=${encodeURIComponent(s)}&city=${encodeURIComponent(c)}&hotel=${encodeURIComponent(h)}`);
    const ids = (await r.json()).review_ids;
    fillOptions(revSel, ids, 'Select review ID'); revSel.disabled = false;
  });

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    resultEl.innerHTML = '';
    const s = stateSel.value, c = citySel.value, h = hotelSel.value, rid = revSel.value;
    if (!s || !c || !h || !rid) return;

    showOverlay();
    try {
      const resp = await fetch('/api/analyse', {
        method: 'POST',
        headers: {'Content-Type':'application/json'},
        body: JSON.stringify({ state: s, city: c, hotel: h, review_id: rid })
      });
      const data = await resp.json();
      renderResult(resultEl, data);
    } catch (err) {
      resultEl.innerHTML = `<div class="alert alert-danger">Failed to analyze. ${String(err)}</div>`;
    } finally {
      hideOverlay();
    }
  });
};

// -------- Write page logic --------
const mountWrite = () => {
  const form = document.getElementById('write-form');
  const ta   = document.getElementById('txt-review');
  const resultEl = document.getElementById('result');
  resultEl.innerHTML = '';
  if (!form) return;

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const text = (ta.value || '').trim();
    if (!text) return;
    resultEl.innerHTML = '';

    showOverlay();
    try {
      const resp = await fetch('/api/analyse', {
        method: 'POST',
        headers: {'Content-Type':'application/json'},
        body: JSON.stringify({ text })
      });
      const data = await resp.json();
      renderResult(resultEl, data);
    } catch (err) {
      resultEl.innerHTML = `<div class="alert alert-danger">Failed to analyze. ${String(err)}</div>`;
    } finally {
      hideOverlay();
    }
  });
};

document.addEventListener('DOMContentLoaded', () => {
  mountAnalyse();
  mountWrite();
});


