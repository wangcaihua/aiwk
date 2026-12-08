import React from "react";
import { parseHighlightLines } from "../timing";
import type { SceneComponentProps } from "./TitleScene";
import { SceneFrame } from "./SceneFrame";

function extractCode(scene: SceneComponentProps["scene"]): {
  code: string;
  language: string;
  filename?: string;
} {
  const payloadCode = scene.payload?.code;
  if (typeof payloadCode === "string") {
    return {
      code: payloadCode,
      language: "text",
      filename: scene.meta?.filename,
    };
  }
  if (payloadCode && typeof payloadCode === "object") {
    return {
      code: payloadCode.code ?? payloadCode.content ?? "",
      language: payloadCode.language ?? "text",
      filename: payloadCode.filename ?? scene.meta?.filename,
    };
  }
  return {
    code: scene.payload?.markdown ?? "",
    language: "text",
    filename: scene.meta?.filename,
  };
}

function resolveLineHighlights(
  scene: SceneComponentProps["scene"],
  beatIndex: number,
  beatLines?: string | number[],
): Set<number> {
  if (beatLines) {
    return parseHighlightLines(beatLines);
  }
  const metaHl = scene.meta?.highlight_lines;
  if (Array.isArray(metaHl)) {
    return parseHighlightLines(metaHl[beatIndex]);
  }
  if (metaHl && typeof metaHl === "object") {
    return parseHighlightLines(metaHl[String(beatIndex)]);
  }
  return new Set();
}

export const CodeScene: React.FC<SceneComponentProps> = ({
  scene,
  theme,
  activeBeat,
}) => {
  const { code, language, filename } = extractCode(scene);
  const lines = code.replace(/\r\n/g, "\n").split("\n");
  const highlighted = resolveLineHighlights(
    scene,
    activeBeat.beatIndex,
    activeBeat.beat?.cues?.lines,
  );
  const hasHighlight = highlighted.size > 0;
  const fontSize = lines.length > 22 ? 20 : lines.length > 15 ? 23 : 26;

  return (
    <SceneFrame scene={scene} theme={theme}>
      <div
        style={{
          position: "absolute",
          top: 128,
          left: 72,
          right: 72,
          bottom: 148,
          borderRadius: 20,
          backgroundColor: theme.codeBg,
          border: `1px solid ${theme.border}`,
          overflow: "hidden",
          display: "flex",
          flexDirection: "column",
          boxShadow: "0 20px 60px rgba(0, 0, 0, 0.32)",
        }}
      >
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            padding: "14px 24px",
            borderBottom: `1px solid ${theme.border}`,
            backgroundColor: "rgba(255,255,255,0.03)",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <span
              style={{
                width: 12,
                height: 12,
                borderRadius: "50%",
                backgroundColor: "#ef4444",
              }}
            />
            <span
              style={{
                width: 12,
                height: 12,
                borderRadius: "50%",
                backgroundColor: "#f59e0b",
              }}
            />
            <span
              style={{
                width: 12,
                height: 12,
                borderRadius: "50%",
                backgroundColor: "#22c55e",
              }}
            />
            {filename && (
              <span
                style={{
                  marginLeft: 14,
                  fontFamily: theme.fontMono,
                  fontSize: 20,
                  color: "#cbd5e1",
                }}
              >
                {filename}
              </span>
            )}
          </div>
          <span
            style={{
              fontFamily: theme.fontMono,
              fontSize: 18,
              color: theme.accent,
              textTransform: "uppercase",
              letterSpacing: "0.08em",
            }}
          >
            {language}
          </span>
        </div>

        <div
          style={{
            flex: 1,
            padding: "20px 0",
            overflow: "hidden",
            fontFamily: theme.fontMono,
            fontSize,
            lineHeight: 1.55,
          }}
        >
          {lines.map((line, i) => {
            const lineNum = i + 1;
            const isHl = highlighted.has(lineNum);
            return (
              <div
                key={lineNum}
                style={{
                  display: "flex",
                  padding: "2px 28px",
                  backgroundColor: isHl
                    ? theme.codeHighlightBg
                    : "transparent",
                  borderLeft: `4px solid ${
                    isHl ? theme.codeHighlightBorder : "transparent"
                  }`,
                  opacity: hasHighlight && !isHl ? 0.42 : 1,
                }}
              >
                <span
                  style={{
                    width: 56,
                    color: isHl ? theme.accent : "#64748b",
                    userSelect: "none",
                    textAlign: "right",
                    paddingRight: 22,
                    flexShrink: 0,
                  }}
                >
                  {lineNum}
                </span>
                <span
                  style={{
                    color: "#e2e8f0",
                    whiteSpace: "pre",
                  }}
                >
                  {line.length > 0 ? line : " "}
                </span>
              </div>
            );
          })}
        </div>
      </div>
    </SceneFrame>
  );
};
