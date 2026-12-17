"use client";

import { CodeBlock } from "./CodeBlock";
import { cn } from "@/lib/utils";
import type { ReactNode } from "react";

function renderInline(text: string): ReactNode[] {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`)/g).filter(Boolean);
  return parts.map((part, i) => {
    if (part.startsWith("**") && part.endsWith("**") && part.length > 4) {
      return (
        <strong key={i} className="font-semibold text-foreground">
          {part.slice(2, -2)}
        </strong>
      );
    }
    if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
      return (
        <code
          key={i}
          className="rounded bg-background/90 px-1.5 py-0.5 font-mono text-[12px] text-accent"
        >
          {part.slice(1, -1)}
        </code>
      );
    }
    return <span key={i}>{part}</span>;
  });
}

export function stripCodeFence(raw: string): { code: string; language?: string } {
  const trimmed = raw.trim();
  const match = trimmed.match(/^```([a-zA-Z0-9_-]*)\n([\s\S]*?)\n?```$/);
  if (match) {
    return {
      language: match[1] || undefined,
      code: match[2].trimEnd(),
    };
  }
  return { code: trimmed };
}

function renderProseBlock(block: string, keyPrefix: string) {
  const lines = block.split("\n");
  const blocks: ReactNode[] = [];
  let listItems: { ordered: boolean; text: string }[] = [];
  let paragraphLines: string[] = [];

  const flushParagraph = (idx: number) => {
    if (!paragraphLines.length) return;
    blocks.push(
      <p key={`${keyPrefix}-p-${idx}`} className="leading-relaxed">
        {paragraphLines.map((line, lineIdx) => (
          <span key={lineIdx}>
            {lineIdx > 0 && <br />}
            {renderInline(line)}
          </span>
        ))}
      </p>
    );
    paragraphLines = [];
  };

  const flushList = (idx: number) => {
    if (!listItems.length) return;
    const isOrdered = listItems[0].ordered;
    const Tag = isOrdered ? "ol" : "ul";
    blocks.push(
      <Tag
        key={`${keyPrefix}-l-${idx}`}
        className={cn(
          "space-y-1.5 pl-5",
          isOrdered ? "list-decimal" : "list-disc marker:text-accent"
        )}
      >
        {listItems.map((item, itemIdx) => (
          <li key={itemIdx} className="leading-relaxed">
            {renderInline(item.text)}
          </li>
        ))}
      </Tag>
    );
    listItems = [];
  };

  lines.forEach((rawLine, idx) => {
    const line = rawLine.trimEnd();
    const trimmed = line.trim();

    if (!trimmed) {
      flushParagraph(idx);
      flushList(idx);
      return;
    }

    const headingMatch = trimmed.match(/^#{1,4}\s+(.*)$/);
    if (headingMatch) {
      flushParagraph(idx);
      flushList(idx);
      blocks.push(
        <p key={`${keyPrefix}-h-${idx}`} className="font-semibold text-foreground">
          {renderInline(headingMatch[1])}
        </p>
      );
      return;
    }

    const bulletMatch = trimmed.match(/^[-*•]\s+(.*)$/);
    if (bulletMatch) {
      flushParagraph(idx);
      if (listItems.length && listItems[0].ordered) flushList(idx);
      listItems.push({ ordered: false, text: bulletMatch[1] });
      return;
    }

    const numMatch = trimmed.match(/^\d+[.)]\s+(.*)$/);
    if (numMatch) {
      flushParagraph(idx);
      if (listItems.length && !listItems[0].ordered) flushList(idx);
      listItems.push({ ordered: true, text: numMatch[1] });
      return;
    }

    flushList(idx);
    paragraphLines.push(trimmed);
  });

  flushParagraph(lines.length);
  flushList(lines.length);
  return blocks;
}

export function FormattedText({
  text,
  className,
}: {
  text: string;
  className?: string;
}) {
  const segments = text.split(/(```[a-zA-Z0-9_-]*\n[\s\S]*?```)/g).filter(Boolean);

  return (
    <div className={cn("space-y-3 text-sm text-foreground/85", className)}>
      {segments.map((segment, idx) => {
        if (segment.startsWith("```") && segment.endsWith("```")) {
          const { code, language } = stripCodeFence(segment);
          return <CodeBlock key={idx} code={code} language={language || "code"} />;
        }
        return (
          <div key={idx} className="space-y-2.5">
            {renderProseBlock(segment, `seg-${idx}`)}
          </div>
        );
      })}
    </div>
  );
}
