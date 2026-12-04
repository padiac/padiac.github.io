function allPostsSorted() {
  const posts = Array.isArray(window.POSTS) ? window.POSTS : [];
  return posts
    .map((p) => ({ ...p, _ts: Date.parse(p.date) || 0 }))
    .sort((a, b) => b._ts - a._ts);
}

function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, (c) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
  }[c]));
}

function createMarkdownRenderer() {
  if (!window.markdownit) {
    return null;
  }
  return window.markdownit({
    html: true,
    linkify: true,
    breaks: false
  });
}

function rewriteRelativeImageSources(container, slug) {
  if (!container || !slug) return;
  const noteBase = new URL(`notes/${slug}.md`, window.location.href);
  const assetBase = new URL(`notes-assets/${slug}/`, window.location.href);
  const siteBase = new URL('./', window.location.href);

  container.querySelectorAll('img').forEach((img) => {
    const raw = img.getAttribute('src');
    if (!raw) return;
    const value = raw.trim();
    if (
      !value ||
      value.startsWith('#') ||
      value.startsWith('data:') ||
      value.startsWith('blob:') ||
      /^(?:[a-z]+:)?\/\//i.test(value) ||
      value.startsWith('/')
    ) {
      return;
    }
    try {
      let resolved;
      if (value.startsWith('@assets/')) {
        resolved = new URL(value.slice(8), assetBase);
      } else if (value.startsWith('notes-assets/')) {
        resolved = new URL(value, siteBase);
      } else if (value.startsWith('./') || value.startsWith('../') || value.includes('/')) {
        resolved = new URL(value, noteBase);
      } else {
        resolved = new URL(value, assetBase);
      }
      img.setAttribute('src', resolved.href);
    } catch (err) {
      console.warn('Unable to resolve image path', value, err);
    }
  });
}

function enhanceImages(container) {
  container.querySelectorAll('img').forEach((img) => {
    if (!img.getAttribute('loading')) {
      img.setAttribute('loading', 'lazy');
    }
    img.setAttribute('decoding', 'async');
  });
}

async function renderMermaidBlocks(container) {
  if (!window.mermaid) return;
  const codeBlocks = container.querySelectorAll('pre > code.language-mermaid');
  if (codeBlocks.length === 0) return;
  const dark = window.matchMedia('(prefers-color-scheme: dark)').matches;
  mermaid.initialize({ startOnLoad: false, theme: dark ? 'dark' : 'default' });
  codeBlocks.forEach((code) => {
    const div = document.createElement('div');
    div.className = 'mermaid';
    div.textContent = code.textContent;
    code.parentElement.replaceWith(div);
  });
  await mermaid.run({ querySelector: '.mermaid' });
}

// Syntax highlighting + a copy button on every code block.
function enhanceCodeBlocks(container) {
  container.querySelectorAll('pre > code').forEach((code) => {
    if (window.hljs) {
      const hasLang = [...code.classList].some((c) => c.startsWith('language-'));
      try {
        if (hasLang) window.hljs.highlightElement(code);
        else code.classList.add('hljs');
      } catch (err) {
        console.warn('Highlight failed', err);
      }
    }

    const pre = code.parentElement;
    const wrap = document.createElement('div');
    wrap.className = 'code-block';
    pre.replaceWith(wrap);
    wrap.appendChild(pre);

    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'copy-btn';
    btn.textContent = 'Copy';
    btn.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(code.textContent);
        btn.textContent = 'Copied';
        btn.classList.add('copied');
      } catch (err) {
        btn.textContent = 'Failed';
      }
      setTimeout(() => {
        btn.textContent = 'Copy';
        btn.classList.remove('copied');
      }, 1500);
    });
    wrap.appendChild(btn);
  });
}

// Resolve once MathJax has typeset the container (or immediately if MathJax is unavailable).
async function typesetMath(container) {
  const script = document.getElementById('MathJax-script');
  if (!(window.MathJax && MathJax.typesetPromise) && script) {
    await new Promise((resolve) => {
      script.addEventListener('load', resolve, { once: true });
      script.addEventListener('error', resolve, { once: true });
      setTimeout(resolve, 8000);
    });
  }
  if (!(window.MathJax && MathJax.typesetPromise)) return;
  try {
    await MathJax.startup.promise;
    await MathJax.typesetPromise([container]);
  } catch (err) {
    console.error(err);
  }
}

// Shrink display formulas that are wider than the column (down to 75%)
// so they fit without a horizontal scrollbar. Re-runs on resize.
function fitDisplayMath(container) {
  const MIN_SCALE = 0.75;
  container.querySelectorAll('mjx-container[display="true"]').forEach((c) => {
    if (!c.dataset.naturalWidth) {
      // Tagged equations carry their real width as an inline min-width.
      const math = c.querySelector(':scope > mjx-math');
      const natural = c.style.minWidth ? parseFloat(c.style.minWidth) : math && math.getBoundingClientRect().width;
      if (!natural) return;
      c.dataset.naturalWidth = natural;
    }
    const style = getComputedStyle(c);
    const available = c.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
    const natural = parseFloat(c.dataset.naturalWidth);
    const scale = natural > available ? Math.max(MIN_SCALE, available / natural) : 1;
    c.style.fontSize = scale < 1 ? `${(scale * 100).toFixed(1)}%` : '';
  });
}

function headingId(text, used) {
  let base = text
    .trim()
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, '-')
    .replace(/^-+|-+$/g, '') || 'section';
  let id = base;
  let i = 2;
  while (used.has(id)) id = `${base}-${i++}`;
  used.add(id);
  return id;
}

function buildToc(container) {
  const headings = [...container.querySelectorAll('h2, h3')];
  if (headings.length < 3) return;
  const used = new Set();
  const links = headings.map((h) => {
    if (!h.id) h.id = headingId(h.textContent, used);
    const a = document.createElement('a');
    a.href = `#${h.id}`;
    a.className = h.tagName === 'H3' ? 'lvl-3' : 'lvl-2';
    // Clone children so typeset math renders in the TOC too.
    h.childNodes.forEach((n) => a.appendChild(n.cloneNode(true)));
    return a;
  });

  document.querySelectorAll('.toc').forEach((toc) => {
    const ol = document.createElement('ol');
    links.forEach((a) => {
      const li = document.createElement('li');
      const copy = a.cloneNode(true);
      copy.addEventListener('click', () => {
        const details = toc.closest('details');
        if (details) details.open = false;
      });
      li.appendChild(copy);
      ol.appendChild(li);
    });
    toc.appendChild(ol);
  });

  // Scroll spy: highlight the last heading that has passed the top area.
  const tocLinks = [...document.querySelectorAll('.toc-aside .toc a')];
  let ticking = false;
  function update() {
    ticking = false;
    let current = null;
    for (const h of headings) {
      if (h.getBoundingClientRect().top <= 120) current = h;
      else break;
    }
    tocLinks.forEach((a) => a.classList.toggle('active', current && a.getAttribute('href') === `#${current.id}`));
  }
  window.addEventListener('scroll', () => {
    if (!ticking) {
      ticking = true;
      requestAnimationFrame(update);
    }
  }, { passive: true });
  update();

  // Honour a #hash that points at a heading, now that ids exist.
  if (location.hash) {
    const target = document.getElementById(decodeURIComponent(location.hash.slice(1)));
    if (target) target.scrollIntoView();
  }
}

function renderPostNav(post) {
  const sameCategory = allPostsSorted().filter((p) => p.category === post.category);
  const idx = sameCategory.findIndex((p) => p.slug === post.slug);
  const newer = idx > 0 ? sameCategory[idx - 1] : null;
  const older = idx >= 0 && idx < sameCategory.length - 1 ? sameCategory[idx + 1] : null;
  const link = (p) => `post.html?slug=${encodeURIComponent(p.slug)}`;

  const nav = document.getElementById('post-nav');
  let html = '';
  if (older) html += `<a class="prev" href="${link(older)}"><span>← Previous</span>${escapeHtml(window.displayTitle(older))}</a>`;
  if (newer) html += `<a class="next" href="${link(newer)}"><span>Next →</span>${escapeHtml(window.displayTitle(newer))}</a>`;
  if (html) {
    nav.innerHTML = html;
    nav.hidden = false;
  }

  const shown = new Set([post.slug, newer && newer.slug, older && older.slug]);
  const related = sameCategory.filter((p) => !shown.has(p.slug)).slice(0, 4);
  if (related.length) {
    const section = document.getElementById('related');
    section.querySelector('ul').innerHTML = related
      .map((p) => `<li><a href="${link(p)}">${escapeHtml(window.displayTitle(p))}</a><time>${escapeHtml(window.formatDate(p.date))}</time></li>`)
      .join('');
    section.hidden = false;
  }
}

function setMeta(selector, value) {
  const el = document.querySelector(selector);
  if (el) el.setAttribute('content', value);
}

async function renderPostContent(post, container) {
  const renderer = createMarkdownRenderer();
  if (!renderer) {
    container.innerHTML = '<p class="muted">Markdown renderer unavailable.</p>';
    return;
  }

  container.innerHTML = '<p class="muted">Loading…</p>';
  try {
    const res = await fetch(`notes/${post.slug}.md`, { cache: 'no-cache' });
    if (!res.ok) throw new Error(`Missing markdown for slug ${post.slug}`);
    const markdown = await res.text();

    const reading = document.getElementById('post-reading');
    reading.textContent = `${window.readingMinutes(markdown)} min read`;
    reading.hidden = false;

    // Keep TeX away from markdown-it so `_`, `\\`, `\{`, `\%`, `<` survive intact.
    const { text, store } = window.protectMath(markdown);
    container.innerHTML = window.restoreMath(renderer.render(text), store);
    rewriteRelativeImageSources(container, post.slug);
    enhanceImages(container);
    await renderMermaidBlocks(container);
    enhanceCodeBlocks(container);
    await typesetMath(container);
    fitDisplayMath(container);
    let resizeTimer;
    window.addEventListener('resize', () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => fitDisplayMath(container), 150);
    });
    buildToc(container);
  } catch (err) {
    console.error(err);
    container.innerHTML = '<p class="muted">Content is not available right now.</p>';
  }
}

(async function initPost() {
  const slug = new URLSearchParams(location.search).get('slug');
  const titleEl = document.getElementById('post-title');
  const contentEl = document.getElementById('post-content');
  const post = slug && allPostsSorted().find((p) => p.slug === slug);

  if (!post) {
    titleEl.textContent = 'Not found';
    contentEl.innerHTML = '<p>The post you are looking for does not exist. <a href="ml-notes.html">Browse all notes →</a></p>';
    return;
  }

  // Point the header at the section this post belongs to.
  const sectionKey = window.sectionForCategory(post.category);
  const section = window.SITE_SECTIONS[sectionKey];
  const sectionLink = document.getElementById('section-link');
  sectionLink.textContent = section.label;
  sectionLink.href = section.href;
  document.getElementById('section-tagline').textContent = section.label;

  const catEl = document.getElementById('post-category');
  catEl.textContent = post.category;
  catEl.href = `${section.href}?category=${encodeURIComponent(post.category)}`;
  // Extra tags link to their own tab in the same section.
  (post.tags || []).slice().reverse().forEach((tag) => {
    const tagEl = document.createElement('a');
    tagEl.className = 'chip';
    tagEl.textContent = tag;
    tagEl.href = `${section.href}?category=${encodeURIComponent(tag)}`;
    catEl.after(tagEl);
  });

  const title = window.displayTitle(post);
  titleEl.textContent = title;
  document.title = `${title} · Xingfu Du`;
  if (/[㐀-鿿]/.test(post.title)) document.documentElement.lang = 'zh-CN';
  setMeta('meta[name="description"]', post.summary || '');
  setMeta('meta[property="og:title"]', post.title);
  setMeta('meta[property="og:description"]', post.summary || '');

  const dateEl = document.getElementById('post-date');
  dateEl.textContent = window.formatDate(post.date);
  dateEl.setAttribute('datetime', post.date);

  renderPostNav(post);
  await renderPostContent(post, contentEl);
})();
