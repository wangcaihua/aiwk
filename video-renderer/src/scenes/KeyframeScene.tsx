import React, { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import {
  AbsoluteFill,
  Img,
  continueRender,
  delayRender,
  staticFile,
} from "remotion";
import type { SceneComponentProps } from "./TitleScene";
import { SceneFrame } from "./SceneFrame";

interface KeyframeWindow extends Window {
  setBeat?: (beatIndex: number, beatProgress: number) => void;
}

function getFallbackImage(scene: SceneComponentProps["scene"]): string | null {
  if (scene.meta?.fallback_image) {
    return scene.meta.fallback_image;
  }
  const first = scene.payload?.images?.[0];
  if (!first) return null;
  return typeof first === "string" ? first : first.src;
}

export const KeyframeScene: React.FC<SceneComponentProps> = ({
  scene,
  theme,
  activeBeat,
}) => {
  const keyframeSrc = scene.meta?.keyframe_src;
  const fallbackImage = getFallbackImage(scene);
  const bgTransparent = Boolean(scene.meta?.bg_transparent);

  const iframeRef = useRef<HTMLIFrameElement | null>(null);
  const handleRef = useRef<number | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [failed, setFailed] = useState(false);

  const applyBeat = useCallback(
    (beatIndex: number, beatProgress: number) => {
      try {
        const win = iframeRef.current?.contentWindow as KeyframeWindow | null;
        if (win && typeof win.setBeat === "function") {
          win.setBeat(beatIndex, beatProgress);
        }
      } catch {
        // Ignore cross-origin or transient unload errors
      }
    },
    [],
  );

  // Hold Remotion frame capture until the keyframe HTML has finished loading.
  useEffect(() => {
    if (!keyframeSrc || failed) {
      return;
    }
    const handle = delayRender(`Loading keyframe ${keyframeSrc}`);
    handleRef.current = handle;

    const safetyTimer = window.setTimeout(() => {
      if (handleRef.current !== null) {
        const h = handleRef.current;
        handleRef.current = null;
        continueRender(h);
      }
    }, 15000);

    return () => {
      window.clearTimeout(safetyTimer);
      if (handleRef.current !== null) {
        const h = handleRef.current;
        handleRef.current = null;
        continueRender(h);
      }
    };
  }, [keyframeSrc, failed]);

  // Synchronously drive window.setBeat on every frame once loaded.
  useLayoutEffect(() => {
    if (loaded && !failed) {
      applyBeat(activeBeat.beatIndex, activeBeat.beatProgress);
    }
  }, [loaded, failed, activeBeat.beatIndex, activeBeat.beatProgress, applyBeat]);

  const handleLoad = () => {
    applyBeat(activeBeat.beatIndex, activeBeat.beatProgress);
    setLoaded(true);
    if (handleRef.current !== null) {
      const h = handleRef.current;
      handleRef.current = null;
      continueRender(h);
    }
  };

  const handleError = () => {
    setFailed(true);
    if (handleRef.current !== null) {
      const h = handleRef.current;
      handleRef.current = null;
      continueRender(h);
    }
  };

  const useIframe = Boolean(keyframeSrc) && !failed;

  return (
    <SceneFrame
      scene={scene}
      theme={theme}
      showHeader={false}
      transparentBg={bgTransparent}
    >
      <AbsoluteFill>
        {useIframe ? (
          <iframe
            ref={iframeRef}
            src={staticFile(keyframeSrc!)}
            title={scene.title || scene.id}
            onLoad={handleLoad}
            onError={handleError}
            scrolling="no"
            style={{
              width: 1920,
              height: 1080,
              border: "none",
              display: "block",
              backgroundColor: bgTransparent ? "transparent" : theme.bg,
            }}
          />
        ) : fallbackImage ? (
          <Img
            src={staticFile(fallbackImage)}
            style={{
              width: "100%",
              height: "100%",
              objectFit: "contain",
            }}
          />
        ) : (
          <div
            style={{
              width: "100%",
              height: "100%",
              display: "flex",
              alignItems: "center",
              justifyContent: "center",
              color: theme.textMuted,
              fontSize: 32,
            }}
          >
            Missing keyframe_src for {scene.id}
          </div>
        )}
      </AbsoluteFill>
    </SceneFrame>
  );
};
