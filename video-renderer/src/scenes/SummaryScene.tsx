import React from "react";
import type { SceneComponentProps } from "./TitleScene";
import { SceneFrame } from "./SceneFrame";

interface ParsedTable {
  headers: string[];
  rows: string[][];
}

function parseMarkdownTable(md: string): ParsedTable | null {
  const lines = md
    .split("\n")
    .map((l) => l.trim())
    .filter((l) => l.startsWith("|") && l.endsWith("|"));
  if (lines.length < 3) return null;

  const splitRow = (line: string): string[] =>
    line
      .slice(1, -1)
      .split("|")
      .map((cell) => cell.trim());

  const headers = splitRow(lines[0]);
  const rows = lines.slice(2).map(splitRow);
  return { headers, rows };
}

export const SummaryScene: React.FC<SceneComponentProps> = ({
  scene,
  theme,
  activeBeat,
}) => {
  const table = parseMarkdownTable(scene.payload?.markdown ?? "");
  const bullets = scene.payload?.bullets ?? [];

  return (
    <SceneFrame scene={scene} theme={theme}>
      <div
        style={{
          position: "absolute",
          top: 132,
          left: 72,
          right: 72,
          bottom: 148,
          display: "flex",
          flexDirection: "column",
          justifyContent: "center",
        }}
      >
        {table ? (
          <div
            style={{
              borderRadius: 20,
              overflow: "hidden",
              border: `1px solid ${theme.border}`,
              backgroundColor: theme.surface,
              boxShadow: "0 20px 56px rgba(0, 0, 0, 0.25)",
            }}
          >
            <table
              style={{
                width: "100%",
                borderCollapse: "collapse",
                fontSize: 26,
              }}
            >
              <thead>
                <tr style={{ backgroundColor: theme.accentSoft }}>
                  {table.headers.map((h, i) => (
                    <th
                      key={i}
                      style={{
                        textAlign: "left",
                        padding: "22px 28px",
                        color: theme.accent,
                        fontWeight: 700,
                        borderBottom: `2px solid ${theme.border}`,
                      }}
                    >
                      {h}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {table.rows.map((row, rIdx) => {
                  const isActive = rIdx === activeBeat.beatIndex;
                  return (
                    <tr
                      key={rIdx}
                      style={{
                        backgroundColor: isActive
                          ? theme.surfaceElevated
                          : "transparent",
                        borderBottom: `1px solid ${theme.border}`,
                      }}
                    >
                      {row.map((cell, cIdx) => (
                        <td
                          key={cIdx}
                          style={{
                            padding: "20px 28px",
                            color: cIdx === 0 ? theme.text : theme.textMuted,
                            fontWeight: cIdx === 0 || isActive ? 600 : 400,
                          }}
                        >
                          {cell}
                        </td>
                      ))}
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <div
            style={{
              display: "grid",
              gridTemplateColumns:
                bullets.length >= 4 ? "1fr 1fr" : "repeat(auto-fit, minmax(420px, 1fr))",
              gap: 28,
            }}
          >
            {bullets.map((item, idx) => {
              const isCurrent = idx === activeBeat.beatIndex;
              return (
                <div
                  key={idx}
                  style={{
                    padding: "32px 36px",
                    borderRadius: 22,
                    backgroundColor: isCurrent
                      ? theme.surfaceElevated
                      : theme.surface,
                    border: `2px solid ${
                      isCurrent ? theme.accent : theme.border
                    }`,
                    display: "flex",
                    flexDirection: "column",
                    gap: 14,
                  }}
                >
                  <div
                    style={{
                      fontFamily: theme.fontMono,
                      fontSize: 20,
                      color: theme.accent,
                      fontWeight: 700,
                    }}
                  >
                    TAKEAWAY {String(idx + 1).padStart(2, "0")}
                  </div>
                  <div
                    style={{
                      fontSize: 28,
                      lineHeight: 1.45,
                      color: theme.text,
                    }}
                  >
                    {item}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </SceneFrame>
  );
};
