import React from "react";
import { Img, interpolate, staticFile, useCurrentFrame } from "remotion";
import type { ActiveBeatState, Scene, ThemeTokens } from "../types";
import { SceneFrame } from "./SceneFrame";

export interface SceneComponentProps {
  scene: Scene;
  theme: ThemeTokens;
  activeBeat: ActiveBeatState;
}

function getImageSrc(
  item: string | { src: string; alt?: string } | undefined,
): string | null {
  if (!item) return null;
  return typeof item === "string" ? item : item.src;
}

export const TitleScene: React.FC<SceneComponentProps> = ({ scene, theme }) => {
  const frame = useCurrentFrame();
  const titleY = interpolate(frame, [0, 22], [28, 0], {
    extrapolateRight: "clamp",
  });
  const titleOpacity = interpolate(frame, [0, 18], [0, 1], {
    extrapolateRight: "clamp",
  });
  const barWidth = interpolate(frame, [6, 30], [0, 140], {
    extrapolateLeft: "clamp",
    extrapolateRight: "clamp",
  });

  const badge = scene.meta?.badge;
  const subtitle = scene.meta?.subtitle || scene.payload?.markdown?.trim();
  const author = scene.meta?.author;
  const coverSrc = getImageSrc(scene.payload?.images?.[0]);

  return (
    <SceneFrame scene={scene} theme={theme} showHeader={false}>
      <div
        style={{
          position: "absolute",
          inset: 0,
          display: "flex",
          flexDirection: "row",
          alignItems: "center",
          justifyContent: coverSrc ? "space-between" : "center",
          padding: "96px 120px 160px 120px",
          gap: 64,
        }}
      >
        <div
          style={{
            flex: 1,
            display: "flex",
            flexDirection: "column",
            alignItems: coverSrc ? "flex-start" : "center",
            textAlign: coverSrc ? "left" : "center",
            transform: `translateY(${titleY}px)`,
            opacity: titleOpacity,
          }}
        >
          {badge && (
            <div
              style={{
                padding: "8px 22px",
                borderRadius: 999,
                backgroundColor: theme.accentSoft,
                border: `1px solid ${theme.border}`,
                color: theme.accent,
                fontSize: 22,
                fontWeight: 600,
                letterSpacing: "0.08em",
                textTransform: "uppercase",
                marginBottom: 28,
              }}
            >
              {badge}
            </div>
          )}

          <h1
            style={{
              margin: 0,
              fontSize: 84,
              lineHeight: 1.12,
              fontWeight: 800,
              fontFamily:
                theme.name === "academic" ? theme.fontSerif : theme.fontSans,
              color: theme.text,
              letterSpacing: "-0.02em",
              maxWidth: 1360,
            }}
          >
            {scene.title}
          </h1>

          <div
            style={{
              width: barWidth,
              height: 6,
              borderRadius: 3,
              background: `linear-gradient(90deg, ${theme.accent}, ${theme.accentSecondary})`,
              marginTop: 32,
              marginBottom: 32,
            }}
          />

          {subtitle && (
            <p
              style={{
                margin: 0,
                fontSize: 34,
                lineHeight: 1.45,
                color: theme.textMuted,
                maxWidth: 1120,
              }}
            >
              {subtitle}
            </p>
          )}

          {author && (
            <div
              style={{
                marginTop: 40,
                fontSize: 24,
                color: theme.textMuted,
                fontFamily: theme.fontMono,
              }}
            >
              {author}
            </div>
          )}
        </div>

        {coverSrc && (
          <div
            style={{
              width: 620,
              height: 460,
              borderRadius: 24,
              overflow: "hidden",
              border: `1px solid ${theme.border}`,
              backgroundColor: theme.surface,
              boxShadow: "0 24px 64px rgba(0,0,0,0.35)",
              flexShrink: 0,
            }}
          >
            <Img
              src={staticFile(coverSrc)}
              style={{
                width: "100%",
                height: "100%",
                objectFit: "cover",
              }}
            />
          </div>
        )}
      </div>
    </SceneFrame>
  );
};
