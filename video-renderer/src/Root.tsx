import React from "react";
import { Composition, staticFile, type CalculateMetadataFunction } from "remotion";
import { StoryboardVideo } from "./StoryboardVideo";
import type { Storyboard } from "./types";

const EMPTY_STORYBOARD: Storyboard = {
  schema_version: "1.0",
  slug: "sample",
  title: "AIWiki Video",
  fps: 30,
  width: 1920,
  height: 1080,
  theme: "dark-tech",
  bgm: null,
  totalDurationInFrames: 90,
  scenes: [],
};

const calculateMetadata: CalculateMetadataFunction<Storyboard> = async ({
  props,
}) => {
  let activeProps = props;

  if (!activeProps?.scenes || activeProps.scenes.length === 0) {
    try {
      const response = await fetch(staticFile("storyboard.json"));
      if (response.ok) {
        activeProps = (await response.json()) as Storyboard;
      }
    } catch {
      // Fall back to empty storyboard if public/storyboard.json is absent
    }
  }

  const fps = activeProps.fps && activeProps.fps > 0 ? activeProps.fps : 30;
  const width = activeProps.width && activeProps.width > 0 ? activeProps.width : 1920;
  const height = activeProps.height && activeProps.height > 0 ? activeProps.height : 1080;
  const computedTotal =
    activeProps.totalDurationInFrames && activeProps.totalDurationInFrames > 0
      ? activeProps.totalDurationInFrames
      : activeProps.scenes.reduce(
          (acc, s) => Math.max(acc, s.startFrame + s.durationInFrames),
          90,
        );

  return {
    durationInFrames: Math.max(1, Math.round(computedTotal)),
    fps,
    width,
    height,
    props: activeProps,
  };
};

export const RemotionRoot: React.FC = () => {
  return (
    <Composition
      id="StoryboardVideo"
      component={StoryboardVideo}
      durationInFrames={90}
      fps={30}
      width={1920}
      height={1080}
      defaultProps={EMPTY_STORYBOARD}
      calculateMetadata={calculateMetadata}
    />
  );
};
