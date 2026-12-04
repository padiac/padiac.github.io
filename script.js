// Shared helpers for every page.

// Robotics / embodied AI paper reading notes. Each area is its own category
// (and its own tab on ml-notes.html); the "Robotics" tab shows all of them.
window.ROBOTICS_CATEGORIES = [
  'Robotics', // own robotics projects; no tab of its own, shown under the Robotics group tab
  'Robotics Foundations',
  'Manipulation',
  'Imitation Learning',
  'Robot RL',
  'Locomotion',
  'Navigation',
  'Robot Perception',
  'VLA',
  'World Models',
  'Robot Data & Sim',
  'HRI & Safety',
  'Robotics Misc'
];

window.SITE_SECTIONS = {
  ml: {
    label: 'Machine Learning Notes',
    href: 'ml-notes.html',
    categories: [
      'Machine Learning',
      'Machine Learning System Design',
      'Statistics',
      'Bayesian Inference',
      'Diffusion',
      'Flow Matching',
      'EBM',
      'LLM Engineering',
      'LLM',
      'AI Research',
      ...window.ROBOTICS_CATEGORIES
    ]
  },
  coding: {
    label: 'Software Engineering',
    href: 'coding-notes.html',
    categories: ['Coding', 'System Design']
  }
};

window.sectionForCategory = function (category) {
  const sections = window.SITE_SECTIONS;
  return Object.keys(sections).find((key) => sections[key].categories.includes(category)) || 'ml';
};

// A post's primary category plus any extra tags (optional `tags` array in posts-data.js).
// The primary category decides the section, breadcrumb and prev/next; tags only add
// the post to more tabs and show extra chips.
window.postCategories = function (post) {
  return [post.category, ...(Array.isArray(post.tags) ? post.tags : [])];
};

// Titles are stored as "<Category> - <Title>"; the category is already shown as a chip.
window.displayTitle = function (post) {
  const prefix = `${post.category} - `;
  return post.title.startsWith(prefix) ? post.title.slice(prefix.length) : post.title;
};

// Rough reading time: ~400 CJK chars/min, ~220 English words/min. Math is ignored.
window.readingMinutes = function (markdown) {
  const text = markdown
    .replace(/\$\$[\s\S]*?\$\$/g, ' ')
    .replace(/\$[^$\n]*\$/g, ' ')
    .replace(/```[\s\S]*?```/g, ' ');
  const cjk = (text.match(/[㐀-鿿]/g) || []).length;
  const words = (text.replace(/[㐀-鿿]/g, ' ').match(/[A-Za-z0-9]+/g) || []).length;
  return Math.max(1, Math.round(cjk / 400 + words / 220));
};

window.formatDate = function (value) {
  const ts = Date.parse(value);
  return Number.isFinite(ts) ? new Date(ts).toISOString().slice(0, 10) : value;
};

const currentYear = document.querySelector('#year');
if (currentYear) {
  currentYear.textContent = new Date().getFullYear();
}

var eh = document.getElementById('email-holder');
if (eh) {
  var addr = ['pppadiac', 'gmail.com'].join('@');
  var a = document.createElement('a');
  a.href = 'mail' + 'to:' + addr;
  a.textContent = addr;
  eh.appendChild(a);
}

// Homepage: show how many notes each section has.
document.querySelectorAll('[data-count]').forEach((el) => {
  const section = window.SITE_SECTIONS[el.dataset.count];
  const posts = Array.isArray(window.POSTS) ? window.POSTS : [];
  if (!section || !posts.length) return;
  const n = posts.filter((p) => section.categories.includes(p.category)).length;
  el.textContent = `${n} notes · `;
});
