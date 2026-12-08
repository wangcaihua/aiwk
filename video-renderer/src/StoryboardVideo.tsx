import React from "react";
import {
  AbsoluteFill,
  Audio,
  Sequence,
  staticFile,
  useCurrentFrame,
} from "remotion";
import { BulletsScene } from "./scenes/BulletsScene";
import { CodeScene } from "./scenes/CodeScene";
import { DiagramScene } from "./scenes/DiagramScene";
import { KeyframeScene } from "./scenes/KeyframeScene";
import { MathScene } from "./scenes/MathScene";
import { MediaScene } from "./scenes/MediaScene";
import { SectionScene } from "./scenes/SectionScene";
import { SummaryScene } from "./scenes/SummaryScene";
import { TitleScene } from "./scenes/TitleScene";
import {
  resolveActiveBeat,
  resolveSubtitle,
  resolveTheme,
} from "./timing";
import type { Scene, Storyboard, ThemeTokens } from "./types";

const SceneRenderer: React.FC<{ scene: Scene; theme: ThemeTokens }> = ({
  scene,
  theme,
}) => {
  const sceneFrame = useCurrentFrame();
  const activeBeat = resolveActiveBeat(sceneFrame, scene.beats);
  const subtitle = resolveSubtitle(sceneFrame, scene.beats);

  const renderLayout = () => {
    const props = { scene, theme, activeBeat };
    switch (scene.layout) {
      case "title":
        return <TitleScene {...props} />;
      case "section":
        return <SectionScene {...props} />;
      case "bullets":
        return <BulletsScene {...props} />;
      case "code":
        return <CodeScene {...props} />;
      case "math":
        return <MathScene {...props} />;
      case "media":
        return <MediaScene {...props} />;
      case "diagram":
        return <DiagramScene {...props} />;
      case "summary":
        return <SummaryScene {...props} />;
      case "keyframe":
        return <KeyframeScene {...props} />;
      default:
        return <BulletsScene {...props} />;
    }
  };

  return (
    <AbsoluteFill>
      {renderLayout()}

      {scene.beats.map((beat) =>
        beat.audio ? (
          <Sequence
            key={`audio-${scene.id}-${beat.index}`}
            from={beat.startFrame}
            durationInFrames={Math.max(1, beat.durationInFrames)}
          >
            <Audio src={staticFile(beat.audio)} />
          </Sequence>
        ) : null,
      )}

      {subtitle.text && subtitle.opacity > 0.01 && (
        <div
          style={{
            position: "absolute",
            left: 96,
            right: 96,
            bottom: 36,
            display: "flex",
            justifyContent: "center",
            pointerEvents: "none",
            opacity: subtitle.opacity,
            zIndex: 50,
          }}
        >
          <div
            style={{
              maxWidth: 1520,
              padding: "16px 32px",
              borderRadius: 16,
              backgroundColor: theme.subtitleBg,
              border: `1px solid ${theme.border}`,
              color: theme.subtitleText,
              fontFamily: theme.fontSans,
              fontSize: 30,
              lineHeight: 1.4,
              fontWeight: 500,
              textAlign: "center",
              boxShadow: "0 12px 32px rgba(0, 0, 0, 0.38)",
            }}
          >
            {subtitle.text}
          </div>
        </div>
      )}
    </AbsoluteFill>
  );
};

function isBgmAssetPath(bgm: string | null | undefined): bgm is string {
  if (!bgm) return false;
  if (bgm === "none" || bgm === "subtle-tech" || bgm === "ambient") {
    return false;
  }
  return bgm.includes("/") || bgm.includes(".");
}

export const StoryboardVideo: React.FC<Storyboard> = (storyboard) => {
  const theme = resolveTheme(storyboard.theme);
  const scenes = storyboard.scenes ?? [];

  return (
    <AbsoluteFill style={{ backgroundColor: theme.bg }}>
      {isBgmAssetPath(storyboard.bgm) && (
        <Audio src={staticFile(storyboard.bgm)} volume={0.14} loop />
      )}

      {scenes.map((scene) => (
        <Sequence
          key={scene.id}
          from={scene.startFrame}
          durationInFrames={Math.max(1, scene.durationInFrames)}
          name={`${scene.id} | ${scene.layout} | ${scene.title}`}
        >
          <SceneRenderer scene={scene} theme={theme} />
        </Sequence>
      ))}
    </AbsoluteFill>
  );
};
