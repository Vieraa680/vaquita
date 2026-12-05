export function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = String(text ?? "");
  return div.innerHTML;
}

export function formatMessage(text) {
  if (!text) return "";

  let html = escapeHtml(text);

  const codeBlocks = [];
  html = html.replace(/```([\w-]*)\n([\s\S]*?)```/g, (_match, _lang, code) => {
    const idx = codeBlocks.length;
    const trimmed = code.trim();
    codeBlocks.push(
      `<div class="code-block"><button type="button" class="copy-code-btn">Copiar</button><pre><code>${trimmed}</code></pre></div>`
    );
    return `@@CODEBLOCK_${idx}@@`;
  });

  const inlineCodes = [];
  html = html.replace(/`([^`]+)`/g, (_match, code) => {
    const idx = inlineCodes.length;
    inlineCodes.push(`<code>${code}</code>`);
    return `@@INLINECODE_${idx}@@`;
  });

  const links = [];
  html = html.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (_match, label, url) => {
    const idx = links.length;
    links.push(`<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`);
    return `@@LINK_${idx}@@`;
  });

  html = html.replace(/^###\s+(.+)$/gm, "<h4>$1</h4>");
  html = html.replace(/^##\s+(.+)$/gm, "<h3>$1</h3>");
  html = html.replace(/^#\s+(.+)$/gm, "<h2>$1</h2>");

  html = html.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/(?<!\*)\*([^*\n]+)\*(?!\*)/g, "<em>$1</em>");

  html = html.replace(/^\s*[-*]\s+(.+)$/gm, '<li data-list="ul">$1</li>');
  html = html.replace(/^\s*\d+\.\s+(.+)$/gm, '<li data-list="ol">$1</li>');
  html = html.replace(/(?:<li data-list="ul">[^\n]*<\/li>\n?)+/g, (block) => {
    return `<ul>${block.replace(/\n/g, "").replace(/ data-list="ul"/g, "")}</ul>`;
  });
  html = html.replace(/(?:<li data-list="ol">[^\n]*<\/li>\n?)+/g, (block) => {
    return `<ol>${block.replace(/\n/g, "").replace(/ data-list="ol"/g, "")}</ol>`;
  });

  html = html.replace(/\n\n+/g, "<br><br>");
  html = html.replace(/\n/g, "<br>");
  html = html.replace(/(<\/(?:h2|h3|h4|ul|ol)>)<br>/g, "$1");

  html = html.replace(/@@LINK_(\d+)@@/g, (_m, idx) => links[Number(idx)] || "");
  html = html.replace(/@@INLINECODE_(\d+)@@/g, (_m, idx) => inlineCodes[Number(idx)] || "");
  html = html.replace(/@@CODEBLOCK_(\d+)@@/g, (_m, idx) => codeBlocks[Number(idx)] || "");

  return html;
}

export function formatError(msg) {
  const text = String(msg || "");
  if (text.includes("(429)") || text.includes("OTPM") || text.includes("Request too large")) {
    return `
      <div class="error-notice">
        Límite de tokens alcanzado en el proveedor actual. Probá con una consulta más breve o cambiá el modelo/proveedor en <code>.env</code>.
      </div>
    `;
  }
  return `<div class="error-notice">${escapeHtml(text)}</div>`;
}
