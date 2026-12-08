import React from "react";
import { AbsoluteFill, useCurrentFrame } from "remotion";
import { resolveTransition } from "../timing";
import type { Scene, ThemeTokens } from "../types";

export interface SceneFrameProps {
  scene: Scene;
  theme: ThemeTokens;
  showHeader?: boolean;
  transparentBg?: boolean;
  children: React.ReactNode;
}

export const SceneFrame: React.FC<SceneFrameProps> = ({
  scene,
  theme,
  showHeader = true,
  transparentBg = false,
  children,
}) => {
  const frame = useCurrentFrame();
  const trans = resolveTransition(
    scene.transition,
    frame,
    scene.durationInFrames,
  );

  return (
    <AbsoluteFill
      style={{
        background: transparentBg ? "transparent" : theme.bgGradient,
        color: theme.text,
        fontFamily: theme.fontSans,
        opacity: trans.opacity,
        transform: trans.transform,
        clipPath: trans.clipPath,
        overflow: "hidden",
      }}
    >
      {showHeader && (
        <div
          style={{
            position: "absolute",
            top: 44,
            left: 72,
            right: 72,
            display: "flex",
            alignItems: "center",
            gap: 20,
            zIndex: 10,
          }}
        >
          <span
            style={{
              padding: "6px 16px",
              borderRadius: 999,
              backgroundColor: theme.accentSoft,
              border: `1px solid ${theme.border}`,
              color: theme.accent,
              fontFamily: theme.fontMono,
              fontSize: 20,
              fontWeight: 600,
              letterSpacing: "0.06em",
            }}
          >
            {scene.id}
          </span>
          <h2
            style={{
              margin: 0,
              fontSize: 40,
              fontWeight: 700,
              fontFamily:
                theme.name === "academic" ? theme.fontSerif : theme.fontSans,
              color: theme.text,
              letterSpacing: "-0.01em",
            }}
          >
            {scene.title}
          </h2>
        </div>
      )}
      {children}
    </AbsoluteFill>
  );
};
