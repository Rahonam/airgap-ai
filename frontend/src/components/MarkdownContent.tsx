import { useState, type ReactNode } from "react";
import { CheckIcon, CopyIcon } from "./Icons";

type MarkdownContentProps = {
  content: string;
  thinking?: string;
  isStreaming?: boolean;
};

type ContentSegment =
  | { type: "text"; value: string }
  | { type: "code"; lang: string; value: string };

function extractThinking(
  rawContent: string,
  explicitThinking?: string
): { thinkingText: string; answerText: string } {
  const thinkingParts: string[] = [];
  if (explicitThinking?.trim()) {
    thinkingParts.push(explicitThinking.trim());
  }

  let remaining = rawContent;
  const closedRegex = /<think>([\s\S]*?)<\/think>/g;
  remaining = remaining.replace(closedRegex, (_, inner: string) => {
    if (inner.trim()) thinkingParts.push(inner.trim());
    return "";
  });

  // Handle unclosed <think> block while response is still streaming.
  const openIdx = remaining.indexOf("<think>");
  if (openIdx !== -1) {
    const partialThinking = remaining.slice(openIdx + 7).trim();
    if (partialThinking) thinkingParts.push(partialThinking);
    remaining = remaining.slice(0, openIdx);
  }

  return {
    thinkingText: thinkingParts.join("\n\n"),
    answerText: remaining.trimStart(),
  };
}

function splitCodeBlocks(text: string): ContentSegment[] {
  const segments: ContentSegment[] = [];
  const lines = text.split("\n");
  let textBuffer: string[] = [];
  let codeBuffer: string[] = [];
  let inCode = false;
  let codeLang = "";

  for (const line of lines) {
    const trimmed = line.trimStart();
    if (!inCode && trimmed.startsWith("```")) {
      if (textBuffer.length) {
        segments.push({ type: "text", value: textBuffer.join("\n") });
        textBuffer = [];
      }
      inCode = true;
      codeLang = trimmed.slice(3).trim();
      codeBuffer = [];
    } else if (inCode && trimmed.startsWith("```")) {
      segments.push({
        type: "code",
        lang: codeLang,
        value: codeBuffer.join("\n"),
      });
      inCode = false;
      codeLang = "";
      codeBuffer = [];
    } else if (inCode) {
      codeBuffer.push(line);
    } else {
      textBuffer.push(line);
    }
  }

  if (inCode) {
    segments.push({
      type: "code",
      lang: codeLang,
      value: codeBuffer.join("\n"),
    });
  } else if (textBuffer.length) {
    segments.push({ type: "text", value: textBuffer.join("\n") });
  }

  return segments;
}

function renderInline(text: string): ReactNode[] {
  const nodes: ReactNode[] = [];
  const tokenRegex =
    /(`[^`]+`|\*\*[^*]+\*\*|__[^_]+__|~~[^~]+~~|\*[^*]+\*|(?<!\w)_[^_\s][^_]*_(?!\w)|\[[^\]]+\]\([^)]+\))/g;

  let lastIndex = 0;
  let match: RegExpExecArray | null;
  let key = 0;

  while ((match = tokenRegex.exec(text)) !== null) {
    if (match.index > lastIndex) {
      nodes.push(text.slice(lastIndex, match.index));
    }

    const token = match[0];
    if (token.startsWith("`") && token.endsWith("`")) {
      nodes.push(
        <code key={key++} className="inline-code">
          {token.slice(1, -1)}
        </code>
      );
    } else if (
      (token.startsWith("**") && token.endsWith("**")) ||
      (token.startsWith("__") && token.endsWith("__"))
    ) {
      nodes.push(<strong key={key++}>{token.slice(2, -2)}</strong>);
    } else if (token.startsWith("~~") && token.endsWith("~~")) {
      nodes.push(<del key={key++}>{token.slice(2, -2)}</del>);
    } else if (
      (token.startsWith("*") && token.endsWith("*")) ||
      (token.startsWith("_") && token.endsWith("_"))
    ) {
      nodes.push(<em key={key++}>{token.slice(1, -1)}</em>);
    } else if (token.startsWith("[")) {
      const linkMatch = /^\[([^\]]+)\]\(([^)]+)\)$/.exec(token);
      if (linkMatch) {
        const [, label, href] = linkMatch;
        const safeHref =
          href.startsWith("http://") || href.startsWith("https://")
            ? href
            : undefined;
        if (safeHref) {
          nodes.push(
            <a
              key={key++}
              href={safeHref}
              target="_blank"
              rel="noreferrer noopener"
            >
              {label}
            </a>
          );
        } else {
          nodes.push(token);
        }
      } else {
        nodes.push(token);
      }
    }

    lastIndex = match.index + token.length;
  }

  if (lastIndex < text.length) {
    nodes.push(text.slice(lastIndex));
  }

  return nodes;
}

function renderTextBlocks(text: string): ReactNode[] {
  const lines = text.split("\n");
  const elements: ReactNode[] = [];
  let i = 0;
  let key = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i++;
      continue;
    }

    // Horizontal rule
    if (/^([-*_]){3,}$/.test(trimmed)) {
      elements.push(<hr key={key++} />);
      i++;
      continue;
    }

    // Headings (# to ####)
    const headingMatch = /^(#{1,4})\s+(.*)$/.exec(trimmed);
    if (headingMatch) {
      const level = headingMatch[1].length;
      const content = renderInline(headingMatch[2]);
      if (level === 1) elements.push(<h1 key={key++}>{content}</h1>);
      else if (level === 2) elements.push(<h2 key={key++}>{content}</h2>);
      else if (level === 3) elements.push(<h3 key={key++}>{content}</h3>);
      else elements.push(<h4 key={key++}>{content}</h4>);
      i++;
      continue;
    }

    // Blockquote
    if (trimmed.startsWith(">")) {
      const quoteLines: string[] = [];
      while (i < lines.length && lines[i].trim().startsWith(">")) {
        quoteLines.push(lines[i].trim().replace(/^>\s?/, ""));
        i++;
      }
      elements.push(
        <blockquote key={key++}>
          {renderInline(quoteLines.join(" "))}
        </blockquote>
      );
      continue;
    }

    // Markdown table (header + separator)
    if (
      trimmed.includes("|") &&
      i + 1 < lines.length &&
      /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])
    ) {
      const parseCells = (row: string) =>
        row
          .trim()
          .replace(/^\|/, "")
          .replace(/\|$/, "")
          .split("|")
          .map((cell) => cell.trim());

      const headers = parseCells(lines[i]);
      i += 2;
      const rows: string[][] = [];
      while (i < lines.length && lines[i].includes("|") && lines[i].trim()) {
        rows.push(parseCells(lines[i]));
        i++;
      }

      elements.push(
        <div key={key++} className="table-wrap">
          <table>
            <thead>
              <tr>
                {headers.map((header, idx) => (
                  <th key={idx}>{renderInline(header)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row, rIdx) => (
                <tr key={rIdx}>
                  {headers.map((_, cIdx) => (
                    <td key={cIdx}>{renderInline(row[cIdx] ?? "")}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      );
      continue;
    }

    // Unordered list
    if (/^[-*+]\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^[-*+]\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^[-*+]\s+/, ""));
        i++;
      }
      elements.push(
        <ul key={key++}>
          {items.map((item, idx) => (
            <li key={idx}>{renderInline(item)}</li>
          ))}
        </ul>
      );
      continue;
    }

    // Ordered list
    if (/^\d+\.\s+/.test(trimmed)) {
      const items: string[] = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        items.push(lines[i].trim().replace(/^\d+\.\s+/, ""));
        i++;
      }
      elements.push(
        <ol key={key++}>
          {items.map((item, idx) => (
            <li key={idx}>{renderInline(item)}</li>
          ))}
        </ol>
      );
      continue;
    }

    // Paragraph (collect consecutive non-special lines)
    const paraLines: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() &&
      !/^(#{1,4}\s+|[-*+]\s+|\d+\.\s+|>\s?|([-*_]){3,}$)/.test(
        lines[i].trim()
      )
    ) {
      paraLines.push(lines[i]);
      i++;
    }
    elements.push(
      <p key={key++}>{renderInline(paraLines.join(" "))}</p>
    );
  }

  return elements;
}

function CodeBlock({ lang, code }: { lang: string; code: string }) {
  const [copied, setCopied] = useState(false);

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // Clipboard unavailable in insecure context.
    }
  }

  return (
    <div className="code-block">
      <div className="code-block-header">
        <span>{lang || "text"}</span>
        <button
          type="button"
          className="code-copy-btn"
          onClick={handleCopy}
          aria-label="Copy code"
        >
          {copied ? (
            <>
              <CheckIcon className="icon-sm" /> Copied
            </>
          ) : (
            <>
              <CopyIcon className="icon-sm" /> Copy
            </>
          )}
        </button>
      </div>
      <pre>
        <code>{code}</code>
      </pre>
    </div>
  );
}

export function MarkdownContent({
  content,
  thinking,
  isStreaming,
}: MarkdownContentProps) {
  const { thinkingText, answerText } = extractThinking(content, thinking);
  const segments = splitCodeBlocks(answerText);

  return (
    <div className="markdown-body">
      {thinkingText && (
        <details className="thinking-block" open={Boolean(isStreaming && !answerText)}>
          <summary>
            {isStreaming && !answerText ? "Thinking..." : "Thinking process"}
          </summary>
          <div className="thinking-content">{thinkingText}</div>
        </details>
      )}

      {!answerText && isStreaming && !thinkingText ? (
        <span className="streaming-placeholder">Generating response...</span>
      ) : (
        segments.map((segment, index) =>
          segment.type === "code" ? (
            <CodeBlock key={index} lang={segment.lang} code={segment.value} />
          ) : (
            <div key={index}>{renderTextBlocks(segment.value)}</div>
          )
        )
      )}
    </div>
  );
}
