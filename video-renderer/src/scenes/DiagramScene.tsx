import React, { useMemo } from "react";
import type { SceneComponentProps } from "./TitleScene";
import { SceneFrame } from "./SceneFrame";

interface GraphNode {
  id: string;
  label: string;
}

interface GraphEdge {
  from: string;
  to: string;
  label?: string;
}

function parseSimpleFlowchart(source: string): {
  nodes: GraphNode[];
  edges: GraphEdge[];
} {
  const nodesMap = new Map<string, GraphNode>();
  const edges: GraphEdge[] = [];

  const ensureNode = (raw: string): string => {
    const trimmed = raw.trim();
    const match = trimmed.match(/^([A-Za-z0-9_]+)\s*(?:[\[\(\{]([^\]\)\}]+)[\]\)\}])?/);
    const id = match ? match[1] : trimmed;
    const label = match && match[2] ? match[2].replace(/^"|"$/g, "") : id;
    if (!nodesMap.has(id) || (match && match[2])) {
      nodesMap.set(id, { id, label });
    }
    return id;
  };

  for (const rawLine of source.split("\n")) {
    const line = rawLine.trim();
    if (
      !line ||
      line.startsWith("%%") ||
      /^(graph|flowchart|subgraph|end|style|classDef)\b/i.test(line)
    ) {
      continue;
    }
    const arrowMatch = line.match(
      /^(.+?)\s*(?:-->|==>|-.->|---)\s*(?:\|([^|]+)\|\s*)?(.+?)$/,
    );
    if (arrowMatch) {
      const from = ensureNode(arrowMatch[1]);
      const edgeLabel = arrowMatch[2]?.trim();
      const to = ensureNode(arrowMatch[3]);
      edges.push({ from, to, label: edgeLabel });
    }
  }

  return { nodes: Array.from(nodesMap.values()), edges };
}

export const DiagramScene: React.FC<SceneComponentProps> = ({
  scene,
  theme,
  activeBeat,
}) => {
  const source = scene.payload?.mermaid ?? scene.payload?.markdown ?? "";
  const parsed = useMemo(() => parseSimpleFlowchart(source), [source]);
  const hasGraph = parsed.nodes.length >= 2 && parsed.edges.length >= 1;

  return (
    <SceneFrame scene={scene} theme={theme}>
      <div
        style={{
          position: "absolute",
          top: 132,
          left: 72,
          right: 72,
          bottom: 148,
          borderRadius: 22,
          backgroundColor: theme.surface,
          border: `1px solid ${theme.border}`,
          padding: 36,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          overflow: "hidden",
        }}
      >
        {hasGraph ? (
          <svg
            viewBox="0 0 1600 720"
            style={{ width: "100%", height: "100%" }}
          >
            <defs>
              <marker
                id="arrow"
                viewBox="0 0 10 10"
                refX="9"
                refY="5"
                markerWidth="8"
                markerHeight="8"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill={theme.accent} />
              </marker>
            </defs>
            {(() => {
              const count = parsed.nodes.length;
              const cols = Math.min(count, 4);
              const rows = Math.ceil(count / cols);
              const boxW = 300;
              const boxH = 104;
              const gapX = cols > 1 ? (1440 - cols * boxW) / (cols - 1) : 0;
              const gapY = rows > 1 ? (580 - rows * boxH) / (rows - 1) : 0;
              const pos = new Map<string, { x: number; y: number }>();

              parsed.nodes.forEach((n, idx) => {
                const col = idx % cols;
                const row = Math.floor(idx / cols);
                const x = 80 + col * (boxW + gapX);
                const y =
                  rows === 1
                    ? 360 - boxH / 2
                    : 70 + row * (boxH + gapY);
                pos.set(n.id, { x, y });
              });

              return (
                <>
                  {parsed.edges.map((e, idx) => {
                    const p1 = pos.get(e.from);
                    const p2 = pos.get(e.to);
                    if (!p1 || !p2) return null;
                    const x1 = p1.x + boxW;
                    const y1 = p1.y + boxH / 2;
                    const x2 = p2.x;
                    const y2 = p2.y + boxH / 2;
                    const midX = (x1 + x2) / 2;
                    const midY = (y1 + y2) / 2;
                    return (
                      <g key={`edge-${idx}`}>
                        <line
                          x1={x1}
                          y1={y1}
                          x2={x2}
                          y2={y2}
                          stroke={theme.accent}
                          strokeWidth={3.5}
                          markerEnd="url(#arrow)"
                          opacity={0.85}
                        />
                        {e.label && (
                          <text
                            x={midX}
                            y={midY - 10}
                            textAnchor="middle"
                            fill={theme.textMuted}
                            fontSize={20}
                            fontFamily={theme.fontSans}
                          >
                            {e.label}
                          </text>
                        )}
                      </g>
                    );
                  })}

                  {parsed.nodes.map((n, idx) => {
                    const p = pos.get(n.id)!;
                    const isFocused =
                      idx === activeBeat.beatIndex % parsed.nodes.length;
                    return (
                      <g key={n.id}>
                        <rect
                          x={p.x}
                          y={p.y}
                          width={boxW}
                          height={boxH}
                          rx={18}
                          fill={
                            isFocused ? theme.surfaceElevated : theme.bg
                          }
                          stroke={isFocused ? theme.accent : theme.border}
                          strokeWidth={isFocused ? 3.5 : 2}
                        />
                        <text
                          x={p.x + boxW / 2}
                          y={p.y + boxH / 2 + 8}
                          textAnchor="middle"
                          fill={theme.text}
                          fontSize={24}
                          fontWeight={isFocused ? 700 : 500}
                          fontFamily={theme.fontSans}
                        >
                          {n.label}
                        </text>
                      </g>
                    );
                  })}
                </>
              );
            })()}
          </svg>
        ) : (
          <pre
            style={{
              margin: 0,
              width: "100%",
              height: "100%",
              overflow: "hidden",
              padding: 32,
              borderRadius: 16,
              backgroundColor: theme.codeBg,
              color: "#e2e8f0",
              fontFamily: theme.fontMono,
              fontSize: 24,
              lineHeight: 1.55,
              whiteSpace: "pre-wrap",
            }}
          >
            {source}
          </pre>
        )}
      </div>
    </SceneFrame>
  );
};
