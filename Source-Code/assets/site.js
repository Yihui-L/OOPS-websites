"use strict";
document.querySelectorAll(".param-filter").forEach(input => {
  input.addEventListener("input", () => {
    const table = input.closest("label").nextElementSibling;
    const query = input.value.toLowerCase().trim();
    table.querySelectorAll("tbody tr").forEach(row => { row.hidden = !row.textContent.toLowerCase().includes(query); });
  });
});
const filters = [...document.querySelectorAll("[data-filter]")];
function filterGallery() {
  let count = 0;
  document.querySelectorAll("#gallery figure").forEach(figure => {
    figure.hidden = !filters.every(select => !select.value || figure.dataset[select.dataset.filter] === select.value);
    if (!figure.hidden) count++;
  });
  const label = document.getElementById("gallery-count");
  if (label) label.textContent = `${count} / 54 组target`;
}
filters.forEach(select => select.addEventListener("change", filterGallery));
filterGallery();
document.querySelectorAll("#gallery figure > a").forEach(link => link.addEventListener("click", event => {
  event.preventDefault();
  const dialog = document.createElement("dialog");
  const close = document.createElement("button");
  close.textContent = "×";
  close.setAttribute("aria-label", "关闭原图");
  close.title = "关闭原图";
  const img = document.createElement("img");
  img.src = link.href;
  img.alt = link.querySelector("img").alt;
  dialog.append(close, img);
  document.body.append(dialog);
  close.addEventListener("click", () => dialog.close());
  dialog.addEventListener("close", () => dialog.remove());
  dialog.addEventListener("click", e => { if (e.target === dialog) dialog.close(); });
  dialog.showModal();
}));
const searchInput = document.getElementById("search-input");
if (searchInput) {
  const query = new URLSearchParams(location.search).get("q") || "";
  searchInput.value = query;
  fetch("assets/search-index.json").then(r => r.json()).then(index => {
    function search(event) {
      if (event) event.preventDefault();
      const terms = searchInput.value.toLowerCase().trim().split(/\s+/).filter(Boolean);
      const matches = terms.length ? index.filter(row => terms.every(term => (row.title + " " + row.text).toLowerCase().includes(term))) : [];
      const list = document.getElementById("book-matches");
      list.replaceChildren();
      matches.forEach(row => {
        const item = document.createElement("li");
        const link = document.createElement("a");
        link.href = "../" + row.url;
        link.textContent = row.title;
        const excerpt = document.createElement("p");
        const pos = Math.max(0, row.text.toLowerCase().indexOf(terms[0]) - 50);
        excerpt.textContent = row.text.slice(pos, pos+230).trim() + "…";
        item.append(link, excerpt);
        list.append(item);
      });
      document.getElementById("book-count").textContent = terms.length ? `${matches.length} 个页面` : "输入参数、class或物理概念";
    }
    searchInput.closest("form").addEventListener("submit", search);
    searchInput.addEventListener("input", search);
    search();
  }).catch(() => { document.getElementById("book-count").textContent = "搜索索引暂不可用，请使用左侧目录。"; });
}
