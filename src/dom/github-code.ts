const CODE_ROW = 'div.react-file-line[data-testid="code-cell"]';
export const GITHUB_CODE_COMMENT = 'span.pl-c';

export function isGitHubFileView(document: Document): boolean {
  const location = document.location;
  return (
    location?.hostname === 'github.com' && /^\/[^/]+\/[^/]+\/blob\/.+/u.test(location.pathname)
  );
}

export function isGitHubCodeRow(element: Element): boolean {
  return element.matches(CODE_ROW) && isGitHubFileView(element.ownerDocument);
}

export function isGitHubCodeComment(element: Element): boolean {
  if (!element.matches(GITHUB_CODE_COMMENT)) return false;
  const row = element.closest(CODE_ROW);
  if (!row || !isGitHubCodeRow(row)) return false;
  const outerComment = element.parentElement?.closest(GITHUB_CODE_COMMENT) ?? null;
  return !row.contains(outerComment);
}
