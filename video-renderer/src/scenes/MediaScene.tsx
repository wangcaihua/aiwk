import React from "react";
import { Img, interpolate, staticFile, useCurrentFrame } from "remotion";
import type { SceneComponentProps } from "./TitleScene";
import { SceneFrame } from "./SceneFrame";

interface NormalizedImage {
  src: string;
  alt: string;
}

function extractImages(scene: SceneComponentProps["scene"]): NormalizedImage[] {
  const raw = scene.payload?.images ?? [];
  return raw
    .map((item, i) => {
      if (typeof item === "string") {
        return { src: item, alt: `Figure ${i + 1}` };
      }
      return { src: item.src, alt: item.alt || `Figure ${i + 1}` };
    })
    .filter((img) => Boolean(img.src));
}

export const MediaScene: React.FC<SceneComponentProps> = ({ scene, theme }) => {
  const frame = useCurrentFrame();
  const images = extractImages(scene);
  const zoomMode = scene.meta?.zoom ?? "none";
  const progress = interpolate(
    frame,
    [0, Math.max(1, scene.durationInFrames - 1)],
    [0, 1],
    { extrapolateRight: "clamp" },
  );

  const getTransform = (): string => {
    if (zoomMode === "in" || zoomMode === "center") {
      const scale = 1 + progress * 0.08;
      return `scale(${scale.toFixed(4)})`;
    }
    if (zoomMode === "pan") {
      const tx = interpolate(progress, [0, 1], [-18, 18]);
      return `scale(1.06) translateX(${tx.toFixed(2)}px)`;
    }
    return "none";
  };

  return (
    <SceneFrame scene={scene} theme={theme}>
      <div
        style={{
          position: "absolute",
          top: 132,
          left: 72,
          right: 72,
          bottom: 148,
          display: "grid",
          gridTemplateColumns: images.length > 1 ? "1fr 1fr" : "1fr",
          gap: 32,
          alignItems: "center",
          justifyItems: "center",
        }}
      >
        {images.length > 0 ? (
          images.slice(0, 2).map((img, idx) => (
            <div
              key={idx}
              style={{
                width: "100%",
                height: "100%",
                borderRadius: 22,
                overflow: "hidden",
                border: `1px solid ${theme.border}`,
                backgroundColor: theme.surface,
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                boxShadow: "0 20px 56px rgba(0, 0, 0, 0.28)",
              }}
            >
              <Img
                src={staticFile(img.src)}
                style={{
                  width: "100%",
                  height: "100%",
                  objectFit: "contain",
                  transform: getTransform(),
                }}
              />
            </div>
          ))
        ) : (
          <div
            style={{
              width: "100%",
              height: "100%",
              borderRadius: 22,
              border: `2px dashed ${theme.border}`,
              backgroundColor: theme.surface,
              display: "flex",
              flexDirection: "column",
              alignItems: "center",
              justifyContent: "center",
              padding: 48,
              textAlign: "center",
            }}
          >
            <div
              style={{
                fontSize: 28,
                fontWeight: 600,
                color: theme.accent,
                marginBottom: 16,
              }}
            >
              Media Asset Placeholder
            </div>
            {scene.meta?.image_prompt && (
              <div
                style={{
                  fontSize: 24,
                  color: theme.textMuted,
                  maxWidth: 960,
                  lineHeight: 1.5,
                }}
              >
                {scene.meta.image_prompt}
              </div>
            )}
          </div>
        )}
      </div>
    </SceneFrame>
  );
};
