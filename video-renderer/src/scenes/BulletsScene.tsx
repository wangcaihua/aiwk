import React from "react";
import type { SceneComponentProps } from "./TitleScene";
import { SceneFrame } from "./SceneFrame";

function extractBullets(scene: SceneComponentProps["scene"]): string[] {
  if (scene.payload?.bullets && scene.payload.bullets.length > 0) {
    return scene.payload.bullets;
  }
  const md = scene.payload?.markdown ?? "";
  return md
    .split("\n")
    .map((line) => line.trim())
    .filter((line) => /^[-*]\s+/.test(line))
    .map((line) => line.replace(/^[-*]\s+/, ""));
}

export const BulletsScene: React.FC<SceneComponentProps> = ({
  scene,
  theme,
  activeBeat,
}) => {
  const bullets = extractBullets(scene);
  const columns = scene.meta?.columns === 2 ? 2 : 1;
  const totalBeats = Math.max(1, scene.beats.length);
  const activeIdx = activeBeat.beatIndex;

  return (
    <SceneFrame scene={scene} theme={theme}>
      <div
        style={{
          position: "absolute",
          top: 136,
          left: 72,
          right: 72,
          bottom: 148,
          display: "grid",
          gridTemplateColumns: columns === 2 ? "1fr 1fr" : "1fr",
          gap: 24,
          alignContent: "center",
        }}
      >
        {bullets.map((item, idx) => {
          const revealThreshold =
            bullets.length <= totalBeats
              ? idx
              : Math.floor((idx / bullets.length) * totalBeats);
          const isVisible = activeIdx >= revealThreshold;
          const isCurrent = activeIdx === revealThreshold;

          return (
            <div
              key={idx}
              style={{
                display: "flex",
                alignItems: "flex-start",
                gap: 22,
                padding: "26px 32px",
                borderRadius: 20,
                backgroundColor: isCurrent
                  ? theme.surfaceElevated
                  : theme.surface,
                border: `2px solid ${isCurrent ? theme.accent : theme.border}`,
                opacity: isVisible ? (isCurrent ? 1 : 0.78) : 0.16,
                transform: isVisible ? "translateY(0px)" : "translateY(12px)",
                boxShadow: isCurrent
                  ? `0 12px 36px ${theme.accentSoft}`
                  : "none",
              }}
            >
              <div
                style={{
                  width: 44,
                  height: 44,
                  borderRadius: 12,
                  backgroundColor: isCurrent ? theme.accent : theme.accentSoft,
                  color: isCurrent ? "#090d16" : theme.accent,
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  fontFamily: theme.fontMono,
                  fontSize: 22,
                  fontWeight: 700,
                  flexShrink: 0,
                  marginTop: 2,
                }}
              >
                {idx + 1}
              </div>
              <div
                style={{
                  fontSize: 30,
                  lineHeight: 1.45,
                  color: theme.text,
                  fontWeight: isCurrent ? 600 : 400,
                }}
              >
                {item}
              </div>
            </div>
          );
        })}
      </div>
    </SceneFrame>
  );
};
