const markdownCache = new Map();

function loadPosts() {
  const source = Array.isArray(window.POSTS) ? window.POSTS : [];
  return source
    .map((p) => ({ ...p, _ts: Date.parse(p.date) || 0 }))
    .sort((a, b) => b._ts - a._ts);
}

function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, (c) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[c]));
}

function resolveImageSrc(value, slug) {
  if (!value) return null;
  const raw = value.trim();
  if (!raw || raw.startsWith('#') || raw.startsWith('blob:') || raw.startsWith('data:')) {
    return null;
  }
  if (/^(?:[a-z]+:)?\/\//i.test(raw) || raw.startsWith('/')) {
    return raw;
  }

  const noteBase = new URL(`notes/${slug}.md`, window.location.href);
  const assetBase = new URL(`notes-assets/${slug}/`, window.location.href);
  const siteBase = new URL('./', window.location.href);

  try {
    let resolved;
    if (raw.startsWith('@assets/')) {
      resolved = new URL(raw.slice(8), assetBase);
    } else if (raw.startsWith('notes-assets/')) {
      resolved = new URL(raw, siteBase);
    } else if (raw.startsWith('./') || raw.startsWith('../') || raw.includes('/')) {
      resolved = new URL(raw, noteBase);
    } else {
      resolved = new URL(raw, assetBase);
    }
    return resolved.href;
  } catch (err) {
    console.warn('Unable to resolve thumbnail src', raw, err);
    return null;
  }
}

function extractImages(markdown, slug) {
  const regex = /!\[[^\]]*]\(([^)\s]+)(?:\s+"[^"]*")?\)/g;
  const out = [];
  let m;
  while (out.length < 3 && (m = regex.exec(markdown))) {
    const resolved = resolveImageSrc(m[1], slug);
    if (resolved) out.push(resolved);
  }
  return out;
}

// YouTube thumbnails: always ask for the largest size (maxresdefault, 1280x720).
const YT_THUMB = /^(https?:\/\/(?:i\d?\.ytimg\.com|img\.youtube\.com)\/vi\/[^/]+\/)(?:default|mqdefault|hqdefault|sddefault|maxresdefault)\.jpg/i;

function upgradeThumb(src) {
  const m = src.match(YT_THUMB);
  return m ? `${m[1]}maxresdefault.jpg` : src;
}

function probeImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = src;
  });
}

async function loadImageMeta(rawSrc) {
  let src = upgradeThumb(rawSrc);
  let img = await probeImage(src).catch(() => null);
  // Videos without a maxres frame give a 404 / 120x90 placeholder: fall back to hqdefault.
  if (YT_THUMB.test(src) && (!img || img.naturalWidth <= 120)) {
    src = src.replace(/maxresdefault\.jpg/i, 'hqdefault.jpg');
    img = await probeImage(src);
  } else if (!img) {
    throw new Error(`Image failed: ${src}`);
  }
  const ratio = img.naturalWidth && img.naturalHeight ? img.naturalWidth / img.naturalHeight : 1;
  return { src, ratio };
}

function fetchMarkdown(slug) {
  if (!markdownCache.has(slug)) {
    markdownCache.set(
      slug,
      fetch(`notes/${slug}.md`)
        .then((res) => (res.ok ? res.text() : ''))
        .catch(() => '')
    );
  }
  return markdownCache.get(slug);
}

function renderMedia(card, metas) {
  const mediaSlot = card.querySelector('.post-card__media');
  if (!mediaSlot || !metas.length) return;

  if (metas.length === 1) {
    const { src, ratio } = metas[0];
    const wide = ratio > 1.2;
    card.classList.add(wide ? 'media-banner' : 'media-inline');
    mediaSlot.innerHTML = `<div class="thumb ${wide ? 'thumb-banner' : 'thumb-inline'}"><img src="${src}" alt="" loading="lazy" decoding="async" /></div>`;
    return;
  }

  card.classList.add('media-collage');
  // Keep wide frames (e.g. 16:9 video covers) wide instead of cropping them to squares.
  const allWide = metas.every((m) => m.ratio > 1.2);
  mediaSlot.innerHTML = `
    <div class="thumb thumb-collage">
      <div class="collage-grid${allWide ? ' collage-wide' : ''}">
        ${metas
          .map((m) => `<div class="collage-cell"><img src="${m.src}" alt="" loading="lazy" decoding="async" /></div>`)
          .join('')}
      </div>
    </div>`;
}

// Fill reading time and thumbnails only when a card scrolls near the viewport.
async function enhanceCard(card) {
  const slug = card.dataset.slug;
  const markdown = await fetchMarkdown(slug);
  if (!markdown) return;
  const timeSlot = card.querySelector('.read-time');
  if (timeSlot && window.readingMinutes) {
    timeSlot.textContent = `${window.readingMinutes(markdown)} min read`;
    timeSlot.hidden = false;
  }
  const sources = extractImages(markdown, slug);
  if (!sources.length) return;
  const metas = (await Promise.all(sources.map((s) => loadImageMeta(s).catch(() => null)))).filter(Boolean);
  renderMedia(card, metas);
}

const cardObserver =
  'IntersectionObserver' in window
    ? new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            if (!entry.isIntersecting) return;
            cardObserver.unobserve(entry.target);
            enhanceCard(entry.target);
          });
        },
        { rootMargin: '400px 0px' }
      )
    : null;

function cardHtml(p) {
  const date = window.formatDate(p.date);
  return `
    <a class="post-card" data-slug="${escapeHtml(p.slug)}" href="post.html?slug=${encodeURIComponent(p.slug)}">
      <div class="post-card__body">
        <div class="post-card__head">
          ${window.postCategories(p).map((c) => `<span class="chip">${escapeHtml(c)}</span>`).join('')}
          <time class="muted" datetime="${escapeHtml(p.date)}">${escapeHtml(date)}</time>
          <span class="muted dot read-time" hidden></span>
        </div>
        <h3 class="post-card__title">${escapeHtml(window.displayTitle(p))}</h3>
        <p class="post-card__summary">${escapeHtml(p.summary)}</p>
      </div>
      <div class="post-card__media" aria-hidden="true"></div>
    </a>`;
}

function renderPosts(posts) {
  const list = document.getElementById('posts');
  if (!posts.length) {
    list.innerHTML = '<p class="muted">No notes yet.</p>';
    return;
  }

  const groups = new Map();
  posts.forEach((p) => {
    const year = p._ts ? new Date(p._ts).getUTCFullYear() : 'Undated';
    if (!groups.has(year)) groups.set(year, []);
    groups.get(year).push(p);
  });

  list.innerHTML = [...groups.entries()]
    .map(
      ([year, items]) => `
      <section class="year-group">
        <h2 class="year-heading">${year} <small>${items.length} ${items.length === 1 ? 'note' : 'notes'}</small></h2>
        <div class="post-grid">${items.map(cardHtml).join('')}</div>
      </section>`
    )
    .join('');

  list.querySelectorAll('.post-card').forEach((card) => {
    if (cardObserver) cardObserver.observe(card);
    else enhanceCard(card);
  });
}

(function initNotes() {
  const tabs = document.querySelectorAll('.tab');
  const all = loadPosts();
  const splitList = (value) =>
    (value || '')
      .split(',')
      .map((c) => c.trim())
      .filter(Boolean);
  // data-allowed-categories may name a group, e.g. "@robotics" for window.ROBOTICS_CATEGORIES.
  const groups = { '@robotics': window.ROBOTICS_CATEGORIES || [] };
  const expand = (list) => list.flatMap((c) => groups[c] || [c]);
  const allowedCategories = expand(splitList(document.body.dataset.allowedCategories));
  const scoped = allowedCategories.length
    ? all.filter((p) => allowedCategories.includes(p.category))
    : all;

  // A tab normally matches one category; a group tab (data-categories) matches several.
  const tabMatches = new Map();
  tabs.forEach((btn) => {
    const cat = btn.dataset.category;
    tabMatches.set(cat, btn.dataset.categories ? expand(splitList(btn.dataset.categories)) : [cat]);
  });
  const inTab = (cat) => (p) => window.postCategories(p).some((c) => tabMatches.get(cat).includes(c));

  // Add counts to each tab; hide tabs with no notes.
  tabs.forEach((btn) => {
    const cat = btn.dataset.category;
    const n = cat === 'all' ? scoped.length : scoped.filter(inTab(cat)).length;
    if (n === 0 && cat !== 'all') {
      btn.hidden = true;
      return;
    }
    const count = document.createElement('span');
    count.className = 'count';
    count.textContent = n;
    btn.appendChild(count);
  });

  const tabCategories = [...tabs].map((t) => t.dataset.category);
  const requested = new URLSearchParams(location.search).get('category');
  let currentCategory = tabCategories.includes(requested) ? requested : 'all';

  function filtered() {
    return currentCategory === 'all' ? scoped : scoped.filter(inTab(currentCategory));
  }

  function select(category, updateUrl) {
    currentCategory = category;
    tabs.forEach((btn) => {
      const isActive = btn.dataset.category === category;
      btn.classList.toggle('active', isActive);
      btn.setAttribute('aria-selected', isActive ? 'true' : 'false');
      if (isActive) {
        // Scroll only the tab strip horizontally; never move the page.
        const strip = btn.parentElement;
        const left = btn.offsetLeft - strip.offsetLeft;
        if (left < strip.scrollLeft || left + btn.offsetWidth > strip.scrollLeft + strip.clientWidth) {
          strip.scrollLeft = left - 24;
        }
      }
    });
    if (updateUrl) {
      const url = new URL(location.href);
      if (category === 'all') url.searchParams.delete('category');
      else url.searchParams.set('category', category);
      history.replaceState(null, '', url);
    }
    renderPosts(filtered());
  }

  tabs.forEach((btn) => {
    btn.addEventListener('click', () => select(btn.dataset.category, true));
  });

  select(currentCategory, false);
})();
