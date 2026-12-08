import katex from "katex";
import "katex/dist/katex.min.css";
import React, { useMemo } from "react";
import type { SceneComponentProps } from "./TitleScene";
import { SceneFrame } from "./SceneFrame";

function extractFormulas(scene: SceneComponentProps["scene"]): string[] {
  if (scene.payload?.math && scene.payload.math.length > 0) {
    return scene.payload.math;
  }
  const md = scene.payload?.markdown ?? "";
  const matches = Array.from(md.matchAll(/\$\$([\s\S]*?)\$\$/g));
  return matches.map((m) => m[1].trim()).filter(Boolean);
}

export const MathScene: React.FC<SceneComponentProps> = ({
  scene,
  theme,
  activeBeat,
}) => {
  const formulas = useMemo(() => extractFormulas(scene), [scene]);
  const rendered = useMemo(
    () =>
      formulas.map((expr) =>
        katex.renderToString(expr, {
          displayMode: true,
          throwOnError: false,
          strict: false,
        }),
      ),
    [formulas],
  );

  const highlightIdx =
    typeof scene.meta?.highlight_step === "number"
      ? scene.meta.highlight_step
      : activeBeat.beatIndex;

  return (
    <SceneFrame scene={scene} theme={theme}>
      <div
        style={{
          position: "absolute",
          top: 132,
          left: 88,
          right: 88,
          bottom: 148,
          display: "flex",
          flexDirection: "column",
          justifyContent: "center",
          gap: 28,
        }}
      >
        {rendered.map((html, idx) => {
          const isCurrent =
            rendered.length === 1 ||
            idx === Math.min(highlightIdx, rendered.length - 1);
          return (
            <div
              key={idx}
              style={{
                padding: "32px 44px",
                borderRadius: 22,
                backgroundColor: isCurrent
                  ? theme.surfaceElevated
                  : theme.surface,
                border: `2px solid ${isCurrent ? theme.accent : theme.border}`,
                opacity: isCurrent ? 1 : 0.55,
                fontSize: rendered.length > 2 ? 32 : 42,
                color: theme.text,
                boxShadow: isCurrent
                  ? `0 16px 40px ${theme.accentSoft}`
                  : "none",
              }}
              dangerouslySetInnerHTML={{ __html: html }}
            />
          );
        })}

        {scene.meta?.caption && (
          <div
            style={{
              textAlign: "center",
              fontSize: 26,
              color: theme.textMuted,
              marginTop: 8,
            }}
          >
            {scene.meta.caption}
          </div>
        )}
      </div>
    </SceneFrame>
  );
};
