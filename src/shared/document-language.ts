// The attributes survive extension reloads, so stale content cleanup can undo our write.
const SOURCE = 'data-sakutto-source-lang';
const MISSING = 'data-sakutto-lang-missing';
const APPLIED = 'data-sakutto-applied-lang';

export function rememberDocumentLanguage(root: HTMLElement): void {
  if (root.hasAttribute(SOURCE)) return;
  if (!root.hasAttribute('lang')) root.setAttribute(MISSING, '');
  root.setAttribute(SOURCE, root.lang);
}

export function applyDocumentLanguage(root: HTMLElement, language: string): void {
  const previous = root.getAttribute(APPLIED);
  if (previous !== null && root.getAttribute('lang') !== previous) return;
  root.setAttribute(APPLIED, language);
  root.lang = language;
}

export function restoreDocumentLanguage(root: HTMLElement): void {
  const source = root.getAttribute(SOURCE);
  const applied = root.getAttribute(APPLIED);
  // Older content scripts only saved SOURCE.
  if (source !== null && (applied === null || root.getAttribute('lang') === applied)) {
    if (root.hasAttribute(MISSING)) root.removeAttribute('lang');
    else root.lang = source;
  }
  root.removeAttribute(SOURCE);
  root.removeAttribute(MISSING);
  root.removeAttribute(APPLIED);
}
