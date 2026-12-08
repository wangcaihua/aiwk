import React from "react";
import { interpolate, useCurrentFrame } from "remotion";
import type { SceneComponentProps } from "./TitleScene";
import { SceneFrame } from "./SceneFrame";

export const SectionScene: React.FC<SceneComponentProps> = ({
  scene,
  theme,
}) => {
  const frame = useCurrentFrame();
  const scale = interpolate(frame, [0, 20], [0.96, 1], {
    extrapolateRight: "clamp",
  });
  const lineWidth = interpolate(frame, [4, 26], [0, 220], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  const chapterLabel =
    scene.meta?.chapter_num !== undefined
      ? `CHAPTER ${String(scene.meta.chapter_num).padStart(2, "0")}`
      : scene.id;
  const subtitle = scene.meta?.subtitle || scene.payload?.markdown?.trim();

  return (
    <SceneFrame scene={scene} theme={theme} showHeader={false}>
      <div
        style={{
          position: "absolute",
          inset: 0,
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
          padding: "80px 140px 150px 140px",
          transform: `scale(${scale})`,
          textAlign: "center",
        }}
      >
        <div
          style={{
            fontFamily: theme.fontMono,
            fontSize: 28,
            fontWeight: 700,
            letterSpacing: "0.22em",
            color: theme.accent,
            marginBottom: 20,
          }}
        >
          {chapterLabel}
        </div>

        <h1
          style={{
            margin: 0,
            fontSize: 78,
            fontWeight: 800,
            lineHeight: 1.15,
            fontFamily:
              theme.name === "academic" ? theme.fontSerif : theme.fontSans,
            color: theme.text,
            maxWidth: 1400,
          }}
        >
          {scene.title}
        </h1>

        <div
          style={{
            width: lineWidth,
            height: 5,
            borderRadius: 3,
            background: `linear-gradient(90deg, ${theme.accent}, ${theme.accentSecondary})`,
            marginTop: 32,
            marginBottom: 28,
          }}
        />

        {subtitle && (
          <p
            style={{
              margin: 0,
              fontSize: 32,
              lineHeight: 1.5,
              color: theme.textMuted,
              maxWidth: 1080,
            }}
          >
            {subtitle}
          </p>
        )}
      </div>
    </SceneFrame>
  );
};
