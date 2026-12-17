using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEngine;
using Stopwatch = System.Diagnostics.Stopwatch;

namespace Slime
{
    /// <summary>
    /// Stages measured by <see cref="RuntimePerfProbe"/>. Keep Count last.
    /// FixedUpdate-driven stages are reported per fixed step (sum / fixedSteps).
    /// </summary>
    public enum PerfStage
    {
        FixedTotal = 0,
        Simulate,
        SurfaceTotal,
        Render,
        Allocate,
        Splat,
        Blur,
        MarchingCubes,
        Cca,
        Control,
        Bubbles,
        GpuSubmit,
        Count,
    }

    /// <summary>
    /// Release-build performance probe.
    /// Uses FrameTimingManager for per-frame CPU/GPU timings and Stopwatch for stage timings,
    /// so it works in a NON-development build without the Profiler window attached.
    ///
    /// Enable from the command line:
    ///   Slime.exe -perfprobe [-perf-frames=600] [-perf-warmup=60] [-perf-summary=120] [-perf-out=D:/path]
    /// Output: CSV next to the log + a summary block in Player.log.
    /// </summary>
    public class RuntimePerfProbe : MonoBehaviour
    {
        public static bool Capturing { get; private set; }

        private const int StageCount = (int)PerfStage.Count;

        private static readonly string[] StageNames = Enum.GetNames(typeof(PerfStage));
        private static readonly long[] Acc = new long[StageCount];
        private static readonly long[] Stamp = new long[StageCount];
        private static readonly double MsPerTick = 1000.0 / Stopwatch.Frequency;
        private static readonly CultureInfo Inv = CultureInfo.InvariantCulture;
        private static int _steps;
        private static readonly string[] ModeNames = Enum.GetNames(typeof(Slime_PBF.RenderMode));
        private static Slime_PBF.RenderMode _mode;

        private readonly FrameTiming[] _timings = new FrameTiming[1];
        private readonly List<float>[] _stageHist = new List<float>[StageCount];
        private readonly List<float> _frameHist = new List<float>(1024);
        private readonly List<float> _cpuHist = new List<float>(1024);
        private readonly List<float> _gpuHist = new List<float>(1024);
        private readonly StringBuilder _row = new StringBuilder(1024);

        private int _frame;
        private int _warmup;
        private int _totalFrames;
        private int _summaryEvery;
        private string _csvPath;
        private StreamWriter _writer;
        private bool _finished;

        #region Static sampling API

        /// <summary>Call once at the top of each fixed step.</summary>
        public static void BeginFixedStep(Slime_PBF.RenderMode activeMode)
        {
            _mode = activeMode;
            _steps++;
        }

        public static void Begin(PerfStage stage)
        {
            if (!Capturing) return;
            Stamp[(int)stage] = Stopwatch.GetTimestamp();
        }

        public static void End(PerfStage stage)
        {
            if (!Capturing) return;

            int i = (int)stage;
            long start = Stamp[i];
            if (start == 0) return; // unbalanced End, ignore

            Stamp[i] = 0;
            Acc[i] += Stopwatch.GetTimestamp() - start;
        }

        #endregion

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        private static void Bootstrap()
        {
            // Opt-in only: no cost and no side effects in a normal player run.
            if (!HasArg("-perfprobe")) return;

            var go = new GameObject("[RuntimePerfProbe]") { hideFlags = HideFlags.DontSave };
            DontDestroyOnLoad(go);
            go.AddComponent<RuntimePerfProbe>();
        }

        private void Awake()
        {
            DontDestroyOnLoad(gameObject);

            _warmup = Mathf.Max(0, GetIntArg("-perf-warmup", 60));
            _totalFrames = Mathf.Max(1, GetIntArg("-perf-frames", 600));
            _summaryEvery = Mathf.Max(1, GetIntArg("-perf-summary", 120));

            string dir = GetStringArg("-perf-out");
            if (string.IsNullOrEmpty(dir)) dir = Application.persistentDataPath;
            Directory.CreateDirectory(dir);
            _csvPath = Path.Combine(dir, "perfprobe_" + DateTime.Now.ToString("yyyyMMdd_HHmmss", Inv) + ".csv");

            for (int i = 0; i < StageCount; i++) _stageHist[i] = new List<float>(_totalFrames);

            _writer = new StreamWriter(_csvPath, false, new UTF8Encoding(false)) { AutoFlush = false };

            _writer.WriteLine("# RuntimePerfProbe  frames=" + _totalFrames + "  warmup=" + _warmup +
                              "  targetFrameRate=" + Application.targetFrameRate +
                              "  vSync=" + QualitySettings.vSyncCount +
                              "  stopwatchFreq=" + Stopwatch.Frequency +
                              "  ticksPerMs=" + MsPerTick.ToString("F6", Inv));
            _writer.Write("frame,time,frameMs,fixedSteps,cpuFrameTime,cpuMainThread,cpuRenderThread,cpuPresentWait,gpuFrameTime");
            for (int i = 0; i < StageCount; i++)
            {
                _writer.Write(',');
                _writer.Write(StageNames[i]);
            }
            _writer.Write(",renderMode");
            _writer.WriteLine();

            // Keep simulating/rendering while the window is unfocused, otherwise the timeline stalls.
            Application.runInBackground = true;

            // Uncapped run: reveals the real CPU ceiling instead of the 60fps sleep wall.
            if (HasArg("-perf-uncap"))
            {
                QualitySettings.vSyncCount = 0;
                Application.targetFrameRate = -1;
                Debug.Log("[PerfProbe] uncapped: targetFrameRate=-1, vSync=0");
            }

            Capturing = true;
            Debug.Log("[PerfProbe] capturing " + _totalFrames + " frames (warmup " + _warmup + ") -> " + _csvPath);
        }

        private void LateUpdate()
        {
            if (!Capturing || _finished) return;

            FrameTimingManager.CaptureFrameTimings();
            uint got = FrameTimingManager.GetLatestTimings(1, _timings);

            float cpu = got > 0 ? (float)_timings[0].cpuFrameTime : -1f;
            float cpuMain = got > 0 ? (float)_timings[0].cpuMainThreadFrameTime : -1f;
            float cpuRender = got > 0 ? (float)_timings[0].cpuRenderThreadFrameTime : -1f;
            float presentWait = got > 0 ? (float)_timings[0].cpuMainThreadPresentWaitTime : -1f;
            float gpu = got > 0 ? (float)_timings[0].gpuFrameTime : -1f;
            float frameMs = Time.unscaledDeltaTime * 1000f;

            int steps = _steps;
            float div = steps > 0 ? 1f / steps : 0f;

            _row.Clear();
            _row.Append(_frame).Append(',');
            _row.Append(Time.realtimeSinceStartup.ToString("F3", Inv)).Append(',');
            _row.Append(frameMs.ToString("F3", Inv)).Append(',');
            _row.Append(steps).Append(',');
            _row.Append(cpu.ToString("F3", Inv)).Append(',');
            _row.Append(cpuMain.ToString("F3", Inv)).Append(',');
            _row.Append(cpuRender.ToString("F3", Inv)).Append(',');
            _row.Append(presentWait.ToString("F3", Inv)).Append(',');
            _row.Append(gpu.ToString("F3", Inv));

            for (int i = 0; i < StageCount; i++)
            {
                float ms = (float)(Acc[i] * MsPerTick) * div;
                _row.Append(',').Append(ms.ToString("F4", Inv));

                // Frames with no fixed step carry meaningless zeros; keep them out of the stats.
                if (_frame >= _warmup && steps > 0) _stageHist[i].Add(ms);
            }

            _row.Append(',').Append(ModeNames[(int)_mode]);
            _writer.WriteLine(_row.ToString());

            if (_frame >= _warmup)
            {
                _frameHist.Add(frameMs);
                if (cpu >= 0f) _cpuHist.Add(cpu);
                if (gpu >= 0f) _gpuHist.Add(gpu);
            }

            if ((_frame + 1) % 60 == 0) _writer.Flush();
            if ((_frame + 1) % _summaryEvery == 0) LogSummary(false);

            Array.Clear(Acc, 0, StageCount);
            Array.Clear(Stamp, 0, StageCount);
            _steps = 0;
            _frame++;

            if (_frame >= _totalFrames) Finish();
        }

        private void OnApplicationQuit()
        {
            Finish();
        }

        private void OnDestroy()
        {
            Finish();
            Capturing = false;
        }

        private void Finish()
        {
            if (_finished) return;
            _finished = true;

            LogSummary(true);

            if (_writer != null)
            {
                _writer.Flush();
                _writer.Dispose();
                _writer = null;
            }

            Capturing = false;
            Debug.Log("[PerfProbe] done, " + _frame + " frames written to " + _csvPath);

            Application.Quit();
        }

        private void LogSummary(bool final)
        {
            if (_frameHist.Count == 0) return;

            var sb = new StringBuilder(1024);
            sb.Append("[PerfProbe] ").Append(final ? "FINAL" : "partial").Append(" @frame ").Append(_frame)
                .Append("  samples=").Append(_frameHist.Count).Append('\n');
            sb.Append("  frameMs        ").Append(Stats(_frameHist)).Append('\n');
            if (_cpuHist.Count > 0) sb.Append("  cpuFrameTime   ").Append(Stats(_cpuHist)).Append('\n');
            if (_gpuHist.Count > 0) sb.Append("  gpuFrameTime   ").Append(Stats(_gpuHist)).Append('\n');

            // Fixed-step stages last, they are the actionable numbers.
            for (int i = 0; i < StageCount; i++)
            {
                if (_stageHist[i].Count == 0) continue;
                sb.Append("  ").Append(StageNames[i].PadRight(14)).Append(' ').Append(Stats(_stageHist[i])).Append('\n');
            }

            Debug.Log(sb.ToString());
        }

        /// <summary>avg / median / p90 / max, all in ms.</summary>
        private static string Stats(List<float> values)
        {
            int n = values.Count;
            if (n == 0) return "n/a";

            var sorted = new float[n];
            values.CopyTo(sorted);
            Array.Sort(sorted);

            double sum = 0;
            for (int i = 0; i < n; i++) sum += sorted[i];

            float avg = (float)(sum / n);
            float median = sorted[n / 2];
            float p90 = sorted[Mathf.Clamp((int)(n * 0.9f), 0, n - 1)];
            float max = sorted[n - 1];

            return "avg " + avg.ToString("F3", Inv) +
                   "  med " + median.ToString("F3", Inv) +
                   "  p90 " + p90.ToString("F3", Inv) +
                   "  max " + max.ToString("F3", Inv);
        }

        #region Command line

        private static bool HasArg(string name)
        {
            var args = Environment.GetCommandLineArgs();
            for (int i = 0; i < args.Length; i++)
                if (string.Equals(args[i], name, StringComparison.OrdinalIgnoreCase)) return true;
            return false;
        }

        private static string GetStringArg(string name)
        {
            var args = Environment.GetCommandLineArgs();
            string prefix = name + "=";
            for (int i = 0; i < args.Length; i++)
            {
                if (args[i].StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
                    return args[i].Substring(prefix.Length);

                if (string.Equals(args[i], name, StringComparison.OrdinalIgnoreCase) && i + 1 < args.Length)
                {
                    string next = args[i + 1];
                    if (!string.IsNullOrEmpty(next) && next[0] != '-') return next;
                }
            }

            return null;
        }

        private static int GetIntArg(string name, int fallback)
        {
            string raw = GetStringArg(name);
            return int.TryParse(raw, NumberStyles.Integer, Inv, out int value) ? value : fallback;
        }

        #endregion
    }
}
