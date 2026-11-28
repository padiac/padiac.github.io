// Protect TeX math from the Markdown parser.
//
// markdown-it runs before MathJax and would otherwise treat `_` as emphasis,
// turn `\\` into `\`, drop the backslash in `\{ \} \| \, \;`, and eat `<...>`.
// protectMath() swaps every math span for an inert placeholder, Markdown is
// rendered, then restoreMath() puts the original TeX back (HTML-escaped) so
// MathJax sees exactly what the author wrote.
//
// Supported delimiters: $$...$$ (may span lines), $...$, \[...\], \(...\).
// Code fences and inline code spans are left untouched. A literal dollar
// sign is written as \$.
//
// Backward compatibility: older notes escape underscores as \_ inside math.
// Inside math, \_ is turned back into _ (outside \text{...} as well, which
// matches what the old pipeline produced).
(function () {
  const TOKEN = 'MATHPROTECTTOKEN';

  function normalizeTex(tex) {
    return tex.replace(/\\_/g, '_');
  }

  // Split markdown into code / non-code segments.
  function splitCode(md) {
    const parts = [];
    const lines = md.split(/(?<=\n)/);
    let buf = '';
    let fence = null;
    for (const line of lines) {
      // Fences may be indented (e.g. inside list items).
      const m = line.match(/^[ \t]*(`{3,}|~{3,})/);
      if (fence) {
        buf += line;
        if (m && m[1][0] === fence[0] && m[1].length >= fence.length && /^\s*(`{3,}|~{3,})\s*$/.test(line)) {
          parts.push({ code: true, text: buf });
          buf = '';
          fence = null;
        }
      } else if (m) {
        if (buf) parts.push({ code: false, text: buf });
        buf = line;
        fence = m[1];
      } else {
        buf += line;
      }
    }
    if (buf) parts.push({ code: !!fence, text: buf });
    return parts;
  }

  // Scan prose for inline code spans and math spans.
  function scanProse(text, store) {
    let out = '';
    let i = 0;
    const n = text.length;
    while (i < n) {
      const c = text[i];

      if (c === '\\' && i + 1 < n) {
        const nx = text[i + 1];
        if (nx === '$') { out += '\\$'; i += 2; continue; }
        if (nx === '[' || nx === '(') {
          const close = nx === '[' ? '\\]' : '\\)';
          const end = text.indexOf(close, i + 2);
          const body = end > 0 ? text.slice(i + 2, end) : null;
          if (body !== null && (nx === '[' || !/\n\s*\n/.test(body))) {
            out += push(store, body, nx === '[');
            i = end + 2;
            continue;
          }
        }
        out += c + nx;
        i += 2;
        continue;
      }

      if (c === '`') {
        let run = 1;
        while (text[i + run] === '`') run++;
        const ticks = '`'.repeat(run);
        // A code span closes with the same number of backticks, within the same paragraph.
        const para = text.slice(i + run).search(/\n[ \t]*\n/);
        const limit = para < 0 ? text.length : i + run + para;
        let end = text.indexOf(ticks, i + run);
        while (end > 0 && text[end + run] === '`') end = text.indexOf(ticks, end + run + 1);
        if (end > 0 && end < limit) {
          out += text.slice(i, end + run);
          i = end + run;
          continue;
        }
        out += ticks;
        i += run;
        continue;
      }

      if (c === '$') {
        if (text[i + 1] === '$') {
          const end = findClose(text, i + 2, '$$');
          if (end > 0) {
            out += push(store, text.slice(i + 2, end), true);
            i = end + 2;
            continue;
          }
        } else {
          const end = findClose(text, i + 1, '$');
          if (end > 0) {
            const body = text.slice(i + 1, end);
            if (body.trim() && !/\n\s*\n/.test(body)) {
              out += push(store, body, false);
              i = end + 1;
              continue;
            }
          }
        }
      }

      out += c;
      i++;
    }
    return out;
  }

  function findClose(text, from, delim) {
    let j = from;
    while (j < text.length) {
      if (text[j] === '\\') { j += 2; continue; }
      if (text.startsWith(delim, j)) {
        if (delim === '$' && text[j + 1] === '$') return -1;
        return j;
      }
      if (delim === '$' && text[j] === '\n' && /^\s*\n/.test(text.slice(j + 1))) return -1;
      j++;
    }
    return -1;
  }

  function push(store, tex, display) {
    store.push({ tex: normalizeTex(tex), display });
    return `${TOKEN}${store.length - 1}X`;
  }

  function protectMath(markdown) {
    const store = [];
    const text = splitCode(markdown)
      .map((p) => (p.code ? p.text : scanProse(p.text, store)))
      .join('');
    return { text, store };
  }

  function escapeHtml(s) {
    return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  function restoreMath(html, store) {
    const re = new RegExp(`${TOKEN}(\\d+)X`, 'g');
    // A display formula alone in a paragraph: drop the <p> wrapper.
    html = html.replace(new RegExp(`<p>\\s*${TOKEN}(\\d+)X\\s*</p>`, 'g'), (m, k) => {
      const item = store[+k];
      return item && item.display ? `<div class="math-display">\\[${escapeHtml(item.tex)}\\]</div>` : m;
    });
    return html.replace(re, (m, k) => {
      const item = store[+k];
      if (!item) return m;
      return item.display ? `\\[${escapeHtml(item.tex)}\\]` : `\\(${escapeHtml(item.tex)}\\)`;
    });
  }

  window.protectMath = protectMath;
  window.restoreMath = restoreMath;
})();
