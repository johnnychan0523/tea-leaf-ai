const state = {
  file: null,
  previewUrl: null,
  info: null,
  hasResult: false,
  settingsVersion: 0,
  predicting: false,
  autoPredictTimer: null,
  pendingAutoPrediction: false,
};
const byId = id => document.getElementById(id);
const percent = value => `${(value * 100).toFixed(1)}%`;
const modelNames = 'MobileNetV2、ResNet50、EfficientNet-B0';

function showToast(message) {
  const toast = byId('toast');
  toast.textContent = message;
  toast.classList.remove('hidden');
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => toast.classList.add('hidden'), 4500);
}

function setPage(page) {
  document.querySelectorAll('.page').forEach(item => item.classList.toggle('active', item.id === `${page}-page`));
  document.querySelectorAll('.nav-item').forEach(item => item.classList.toggle('active', item.dataset.page === page));
  window.scrollTo({ top: 0, behavior: 'smooth' });
}
document.querySelectorAll('.nav-item').forEach(button => button.addEventListener('click', () => setPage(button.dataset.page)));

function resetEmptyState() {
  byId('empty-result').classList.remove('error');
  byId('empty-title').textContent = '等待葉片照片';
  byId('empty-message').textContent = '選取照片後，辨識結果會顯示在這裡。';
}

function hideResult() {
  state.hasResult = false;
  byId('result-content').classList.add('hidden', 'stale');
  byId('gradcam-block').classList.add('hidden');
  byId('gradcam-block').classList.remove('stale');
  byId('empty-result').classList.remove('hidden');
  byId('result-model-tag').textContent = '尚未分析';
  byId('result-model-tag').classList.remove('error');
  resetEmptyState();
}

function selectFile(file) {
  if (!file) return false;
  if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type.toLowerCase()) && !/\.(jpe?g|png|webp)$/i.test(file.name)) {
    showToast('目前支援 JPG、PNG、WEBP 圖片。');
    return false;
  }
  if (file.size > 12 * 1024 * 1024) {
    showToast('圖片超過 12 MB，請縮小後再上傳。');
    return false;
  }
  clearTimeout(state.autoPredictTimer);
  state.autoPredictTimer = null;
  state.pendingAutoPrediction = false;
  state.file = file;
  state.settingsVersion += 1;
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = URL.createObjectURL(file);
  byId('image-preview').src = state.previewUrl;
  byId('file-meta').textContent = `${file.name} · ${(file.size / 1024 / 1024).toFixed(2)} MB`;
  byId('dropzone').classList.add('hidden');
  byId('sample-area').classList.add('hidden');
  byId('preview-wrap').classList.remove('hidden');
  byId('predict-button').disabled = false;
  updatePreviewFilter();
  hideResult();
  return true;
}

function clearFile() {
  clearTimeout(state.autoPredictTimer);
  state.autoPredictTimer = null;
  state.pendingAutoPrediction = false;
  state.file = null;
  state.settingsVersion += 1;
  if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
  state.previewUrl = null;
  byId('image-file').value = '';
  byId('preview-wrap').classList.add('hidden');
  byId('dropzone').classList.remove('hidden');
  byId('sample-area').classList.remove('hidden');
  byId('predict-button').disabled = true;
  hideResult();
}

function markResultStale() {
  if (state.hasResult && !byId('result-content').classList.contains('hidden')) {
    byId('result-content').classList.add('stale');
    byId('result-model-tag').textContent = '請重新辨識';
  }
  if (!byId('gradcam-block').classList.contains('hidden')) {
    byId('gradcam-block').classList.add('stale');
  }
}

function settingsChanged() {
  state.settingsVersion += 1;
  markResultStale();
}

byId('image-file').addEventListener('change', event => selectFile(event.target.files[0]));
byId('remove-image').addEventListener('click', clearFile);
const dropzone = byId('dropzone');
dropzone.addEventListener('dragover', event => { event.preventDefault(); dropzone.classList.add('dragover'); });
dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
dropzone.addEventListener('drop', event => {
  event.preventDefault();
  dropzone.classList.remove('dragover');
  selectFile(event.dataTransfer.files[0]);
});

document.querySelectorAll('.sample-card').forEach(button => button.addEventListener('click', async () => {
  button.disabled = true;
  try {
    const response = await fetch(button.dataset.sample);
    if (!response.ok) throw new Error('範例照片讀取失敗');
    const blob = await response.blob();
    selectFile(new File([blob], button.dataset.name, { type: 'image/webp' }));
  } catch {
    showToast('範例照片讀取失敗，請稍後再試。');
  } finally {
    button.disabled = false;
  }
}));

function updatePreviewFilter() {
  if (!state.file) return;
  const brightness = Number(byId('brightness').value);
  const blur = Number(byId('blur').value);
  byId('image-preview').style.filter = `brightness(${brightness}) blur(${(blur * .65).toFixed(1)}px)`;
}
function scheduleSliderPrediction() {
  if (!state.file || (!state.hasResult && !state.predicting)) return;
  clearTimeout(state.autoPredictTimer);
  state.autoPredictTimer = setTimeout(() => {
    state.autoPredictTimer = null;
    if (state.predicting) {
      state.pendingAutoPrediction = true;
      return;
    }
    runPrediction();
  }, 450);
}
byId('brightness').addEventListener('input', event => {
  byId('brightness-value').textContent = `${Number(event.target.value).toFixed(1)}×`;
  updatePreviewFilter();
  settingsChanged();
  scheduleSliderPrediction();
});
byId('blur').addEventListener('input', event => {
  byId('blur-value').textContent = `σ ${Number(event.target.value).toFixed(1)}`;
  updatePreviewFilter();
  settingsChanged();
  scheduleSliderPrediction();
});
byId('profile').addEventListener('change', () => {
  byId('profile-note').textContent = modelNames;
  settingsChanged();
});
byId('explain').addEventListener('change', () => settingsChanged());

function renderResult(data) {
  state.hasResult = true;
  byId('empty-result').classList.add('hidden');
  byId('empty-result').classList.remove('error');
  byId('result-content').classList.remove('hidden', 'stale');
  byId('result-model-tag').textContent = `${data.model_count} 個模型`;
  byId('result-model-tag').classList.remove('error');
  byId('prediction-card').classList.toggle('review', !data.accepted);
  byId('prediction-name').textContent = data.prediction.name;
  byId('prediction-description').textContent = data.prediction.description;
  byId('confidence-value').textContent = percent(data.confidence);
  byId('status-badge').textContent = data.status_text;
  byId('status-badge').classList.toggle('review', !data.accepted);
  byId('threshold-text').textContent = `低信心門檻 ${percent(data.threshold)}`;
  byId('top-two-text').textContent = data.top2.map(item => `${item.name} ${percent(item.probability)}`).join('　·　');

  const list = byId('probability-list');
  list.replaceChildren();
  [...data.probabilities].sort((a, b) => b.probability - a.probability).forEach(item => {
    const row = document.createElement('div');
    row.className = 'prob-row';
    const name = document.createElement('span');
    name.className = 'prob-name';
    name.textContent = item.name;
    const track = document.createElement('div');
    track.className = 'prob-track';
    const fill = document.createElement('div');
    fill.className = 'prob-fill';
    fill.style.width = `${Math.max(1, item.probability * 100)}%`;
    track.append(fill);
    const value = document.createElement('span');
    value.className = 'prob-value';
    value.textContent = percent(item.probability);
    row.append(name, track, value);
    list.append(row);
  });

  byId('notice-box').textContent = data.notice;
  const warning = byId('quality-warning');
  if (data.quality_warning) {
    warning.textContent = data.quality_warning;
    warning.classList.remove('hidden');
  } else {
    warning.classList.add('hidden');
  }
  const cam = byId('gradcam-block');
  const maps = Array.isArray(data.gradcam_maps) ? data.gradcam_maps : [];
  if (maps.length) {
    byId('gradcam-model-note').textContent = `${maps.length} 張熱力圖`;
    byId('gradcam-caption').textContent = data.gradcam_caption || '各圖呈現對應模型版本的關注區域。';
    renderGradcams(maps);
    cam.classList.remove('stale');
    cam.classList.remove('hidden');
  } else {
    cam.classList.add('hidden');
    cam.classList.remove('stale');
  }
}

function renderGradcams(maps) {
  const modelOrder = ['mobilenetv2', 'resnet50', 'efficientnetb0'];
  const modelNamesById = {
    mobilenetv2: 'MobileNetV2',
    resnet50: 'ResNet50',
    efficientnetb0: 'EfficientNet-B0',
  };
  const groups = byId('gradcam-groups');
  groups.replaceChildren();
  modelOrder.forEach(architecture => {
    const members = maps.filter(item => item.architecture === architecture);
    if (!members.length) return;
    const group = document.createElement('section');
    group.className = 'gradcam-group';
    const heading = document.createElement('h3');
    heading.textContent = modelNamesById[architecture];
    const items = document.createElement('div');
    items.className = 'gradcam-items';
    members.forEach(member => {
      const card = document.createElement('article');
      card.className = 'gradcam-card';
      const image = document.createElement('img');
      image.src = `data:image/png;base64,${member.image}`;
      image.alt = `${modelNamesById[architecture]} ${member.variant_label} 關注熱力圖`;
      const variant = document.createElement('strong');
      variant.className = 'gradcam-variant';
      variant.textContent = member.variant_label;
      const prediction = document.createElement('span');
      prediction.className = 'gradcam-prediction';
      prediction.textContent = `${member.prediction.name} ${percent(member.probability)}`;
      card.append(image, variant, prediction);
      items.append(card);
    });
    group.append(heading, items);
    groups.append(group);
  });
}

async function runPrediction() {
  if (!state.file) return;
  if (state.predicting) return;
  clearTimeout(state.autoPredictTimer);
  state.autoPredictTimer = null;
  state.pendingAutoPrediction = false;
  state.predicting = true;
  const requestFile = state.file;
  const requestVersion = state.settingsVersion;
  const button = byId('predict-button');
  button.disabled = true;
  if (state.hasResult && !byId('result-content').classList.contains('hidden')) {
    byId('result-content').classList.add('stale');
    byId('result-model-tag').textContent = '更新中';
    byId('loading-state').classList.add('hidden');
  } else {
    byId('result-content').classList.add('hidden');
    byId('empty-result').classList.add('hidden');
    byId('loading-state').classList.remove('hidden');
    byId('result-model-tag').textContent = '分析中';
  }
  byId('result-model-tag').classList.remove('error');

  const body = new FormData();
  body.append('file', requestFile);
  body.append('profile', byId('profile').value);
  body.append('brightness', byId('brightness').value);
  body.append('blur_sigma', byId('blur').value);
  body.append('explain', byId('explain').checked ? 'true' : 'false');
  try {
    const response = await fetch('/api/predict', { method: 'POST', body });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || '無法分析這張照片');
    if (requestVersion === state.settingsVersion && requestFile === state.file) {
      renderResult(data);
    }
  } catch (error) {
    if (requestVersion === state.settingsVersion && requestFile === state.file) {
      state.hasResult = false;
      byId('result-content').classList.add('hidden');
      byId('gradcam-block').classList.add('hidden');
      byId('empty-result').classList.remove('hidden');
      byId('empty-result').classList.add('error');
      byId('empty-title').textContent = '無法分析，請換一張照片';
      byId('empty-message').textContent = error.message || '伺服器暫時無法完成分析，請稍後再試。';
      byId('result-model-tag').textContent = '無法分析，請換一張照片';
      byId('result-model-tag').classList.add('error');
      showToast(error.message || '無法分析這張照片，請換一張再試。');
    }
  } finally {
    state.predicting = false;
    button.disabled = !state.file;
    byId('loading-state').classList.add('hidden');
    const shouldRunPendingPrediction = state.pendingAutoPrediction;
    state.pendingAutoPrediction = false;
    if ((requestVersion !== state.settingsVersion || requestFile !== state.file) && !state.hasResult) {
      byId('empty-result').classList.remove('hidden');
      resetEmptyState();
    }
    if (shouldRunPendingPrediction && state.file) setTimeout(() => runPrediction(), 0);
  }
}

byId('predict-button').addEventListener('click', () => runPrediction());

function renderInfo(info) {
  state.info = info;
  const rows = byId('benchmark-rows');
  rows.replaceChildren();
  info.benchmarks.forEach(item => {
    const row = document.createElement('tr');
    for (const text of [item.name, percent(item.baseline), percent(item.balanced), item.note]) {
      const cell = document.createElement('td');
      cell.textContent = text;
      row.append(cell);
    }
    rows.append(row);
  });
  const limitations = byId('limitations-list');
  limitations.replaceChildren();
  info.limitations.forEach(text => {
    const item = document.createElement('li');
    item.textContent = text;
    limitations.append(item);
  });
  const sources = byId('sources-list');
  sources.replaceChildren();
  info.sources.forEach(source => {
    const item = document.createElement('article');
    item.className = 'source-item';
    const link = document.createElement('a');
    link.href = source.url;
    link.target = '_blank';
    link.rel = 'noopener noreferrer';
    link.textContent = source.name;
    const citation = document.createElement('p');
    citation.textContent = source.citation;
    item.append(link, citation);
    sources.append(item);
  });
}

fetch('/api/info').then(response => {
  if (!response.ok) throw new Error('無法讀取研究資料');
  return response.json();
}).then(renderInfo).catch(() => showToast('研究摘要暫時無法載入。'));

byId('share-link').addEventListener('click', async () => {
  const link = window.location.href.split('#')[0];
  try {
    await navigator.clipboard.writeText(link);
    showToast('分享連結已複製，可以傳給其他人。');
  } catch {
    window.prompt('複製這個連結分享給其他人：', link);
  }
});
