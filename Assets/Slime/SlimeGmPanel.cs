using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Reflection;
using System.Text;
using UnityEngine;

namespace Slime
{
    /// <summary>One field of a saved preset. Values are stored as text so the file stays readable.</summary>
    [Serializable]
    public class GmPresetEntry
    {
        public string type;
        public string field;
        public string value;
    }

    [Serializable]
    public class GmPreset
    {
        public string label;
        public string savedAt;
        public List<GmPresetEntry> values = new List<GmPresetEntry>();
    }

    /// <summary>
    /// Preset plumbing shared by the runtime panel and the editor menu. The panel writes presets
    /// while tuning in play mode; the menu replays one onto the scene components afterwards, because
    /// anything changed in play mode is reverted when play mode ends.
    /// </summary>
    public static class GmPresets
    {
        public const string SlimeType = "Slime_PBF";
        public const string ControllerType = "ControllerTest";

        private static readonly CultureInfo Inv = CultureInfo.InvariantCulture;

        // Public fields the simulation writes itself (blockNum, bubblesNum, minPos...) must never be
        // treated as tunables; only these are public and meant to be changed by hand.
        private static readonly HashSet<string> PublicTunables = new HashSet<string>
        {
            "renderMode", "gridDebug", "componentDebug", "speed", "jumpSpeed",
        };

        /// <summary>Where presets live: next to the project in the editor, in the save folder in a build.</summary>
        public static string Folder
        {
            get
            {
#if UNITY_EDITOR
                return Path.Combine(Directory.GetParent(Application.dataPath).FullName, "GmPresets");
#else
                return Path.Combine(Application.persistentDataPath, "GmPresets");
#endif
            }
        }

        public static bool Supported(Type type) =>
            type == typeof(float) || type == typeof(int) || type == typeof(bool) || type.IsEnum;

        public static bool IsTunable(FieldInfo field)
        {
            if (field.IsStatic || field.IsInitOnly || field.IsLiteral) return false;
            bool serialized = field.IsDefined(typeof(SerializeField), false);
            if (!serialized && !(field.IsPublic && PublicTunables.Contains(field.Name))) return false;
            return Supported(field.FieldType);
        }

        public static IEnumerable<FieldInfo> TunableFields(Type type)
        {
            var fields = type.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
            Array.Sort(fields, (a, b) => string.Compare(a.Name, b.Name, StringComparison.Ordinal));
            foreach (var field in fields)
                if (IsTunable(field))
                    yield return field;
        }

        public static string ToText(FieldInfo field, object target)
        {
            object value = field.GetValue(target);
            switch (value)
            {
                case float f: return f.ToString("R", Inv);
                case int i: return i.ToString(Inv);
                case bool b: return b ? "true" : "false";
                case Enum e: return e.ToString();
                default: return null;
            }
        }

        public static bool TryParse(FieldInfo field, string text, out object value)
        {
            value = null;
            if (string.IsNullOrEmpty(text)) return false;

            Type type = field.FieldType;
            if (type == typeof(float))
            {
                if (!float.TryParse(text, NumberStyles.Float, Inv, out float f)) return false;
                value = f;
                return true;
            }
            if (type == typeof(int))
            {
                if (!int.TryParse(text, NumberStyles.Integer, Inv, out int i)) return false;
                value = i;
                return true;
            }
            if (type == typeof(bool))
            {
                if (!bool.TryParse(text, out bool b)) return false;
                value = b;
                return true;
            }
            if (type.IsEnum)
            {
                try
                {
                    value = Enum.Parse(type, text, true);
                    return true;
                }
                catch (ArgumentException)
                {
                    return false;
                }
            }
            return false;
        }

        /// <summary>Appends every tunable field of <paramref name="target"/> to the preset.</summary>
        public static void Capture(GmPreset preset, string typeName, object target)
        {
            if (target == null) return;

            foreach (var field in TunableFields(target.GetType()))
            {
                string text = ToText(field, target);
                if (text == null) continue;
                preset.values.Add(new GmPresetEntry { type = typeName, field = field.Name, value = text });
            }
        }

        /// <summary>Writes the preset onto a component. Returns how many fields were applied.</summary>
        public static int Apply(GmPreset preset, string typeName, object target)
        {
            if (preset?.values == null || target == null) return 0;

            int applied = 0;
            foreach (var entry in preset.values)
            {
                if (entry == null || entry.type != typeName) continue;

                var field = target.GetType().GetField(entry.field,
                    BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
                if (field == null || !IsTunable(field)) continue;
                if (!TryParse(field, entry.value, out object value)) continue;

                field.SetValue(target, value);
                applied++;
            }
            return applied;
        }

        public static string ToJson(GmPreset preset) => JsonUtility.ToJson(preset, true);

        public static GmPreset FromJson(string json)
        {
            if (string.IsNullOrEmpty(json)) return null;
            try
            {
                return JsonUtility.FromJson<GmPreset>(json);
            }
            catch (Exception e)
            {
                Debug.LogWarning("[Slime GM] preset could not be read: " + e.Message);
                return null;
            }
        }

        public static string[] ListFiles()
        {
            try
            {
                return Directory.Exists(Folder) ? Directory.GetFiles(Folder, "*.json") : Array.Empty<string>();
            }
            catch (Exception e)
            {
                Debug.LogWarning("[Slime GM] preset folder could not be listed: " + e.Message);
                return Array.Empty<string>();
            }
        }
    }

    /// <summary>
    /// In-game tuning panel for the slime. Sliders write straight into the live Slime_PBF and
    /// ControllerTest instances, so every change is visible on the next fixed step - no restart, no
    /// inspector round trip. Presets save the whole set to JSON, and the Slime/GM editor menu replays
    /// a preset onto the scene once the values feel right.
    ///
    /// Spawned automatically in the editor and in development builds; add it to a scene by hand if a
    /// release build needs it.
    /// </summary>
    public class SlimeGmPanel : MonoBehaviour
    {
        [Header("面板")]
        [SerializeField] private KeyCode toggleKey = KeyCode.F1;
        [SerializeField] private bool showOnStart = true;
        [SerializeField] private Rect windowRect = new Rect(12f, 12f, 460f, 660f);

        private sealed class Param
        {
            public string Group;
            public string Label;
            public string Tooltip;
            public object Target;
            public FieldInfo Field;
            public float Min;
            public float Max;
            public string DefaultText;
            // Text the user is typing; null means "show the current value".
            public string Edit;
        }

        private const string FeelGroup = "手感 · 流体";
        private const string ControlGroup = "控制权";
        private const string SurfaceGroup = "表面重建";
        private const string PerfGroup = "模拟开销";
        private const string DebugGroup = "外观与调试";
        private const string PlayerGroup = "玩家";
        private const string OtherGroup = "其他";

        private static readonly CultureInfo Inv = CultureInfo.InvariantCulture;
        private static readonly HashSet<string> WarnedFields = new HashSet<string>();

        private readonly List<Param> _params = new List<Param>();
        private readonly List<string> _groups = new List<string>();
        private readonly HashSet<string> _closed = new HashSet<string>();
        private readonly List<string> _presetFiles = new List<string>();

        private Slime_PBF _slime;
        private ControllerTest _controller;
        private bool _visible;
        private bool _bound;
        private float _rebindTimer;
        private Vector2 _scroll;
        private string _presetName = "preset";
        private string _status = "";

        private float _frameAcc;
        private float _frameMax;
        private int _frameCount;
        private float _frameMsAvg;
        private float _frameMsMax;

        private float _scatterExtent = 6f;
        private float _scatterSpeed = 25f;
        private int _scatterSeed = 1;
        private float _impulseRadius = 3f;
        private float _impulseStrength = 30f;
        private bool _paused;
        private float _timeScale = 1f;

        private GUIStyle _windowStyle;
        private GUIStyle _headerStyle;
        private GUIStyle _rowStyle;
        private GUIStyle _valueStyle;
        private GUIStyle _hintStyle;
        private Texture2D _background;

#if UNITY_EDITOR || DEVELOPMENT_BUILD
        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        private static void Bootstrap()
        {
            if (UnityEngine.Object.FindFirstObjectByType<SlimeGmPanel>() != null) return;

            // No DontSave: objects carrying that flag are invisible to FindFirstObjectByType, which
            // would let a second panel spawn on the next scene load. Runtime objects are never
            // written into the scene file anyway.
            var go = new GameObject("[Slime GM]");
            DontDestroyOnLoad(go);
            go.AddComponent<SlimeGmPanel>();
        }
#endif

        private void Awake()
        {
            _visible = showOnStart;
            _timeScale = Time.timeScale > 0f ? Time.timeScale : 1f;
        }

        private void Start()
        {
            Bind();
            RefreshPresetFiles();
        }

        private void Update()
        {
            if (Input.GetKeyDown(toggleKey))
            {
                _visible = !_visible;
                if (_visible && (!_bound || _slime == null)) Bind();
            }

            // The scene may not have been ready at Start, or the slime was destroyed with its scene.
            if (_visible && (!_bound || _slime == null))
            {
                _rebindTimer -= Time.unscaledDeltaTime;
                if (_rebindTimer <= 0f)
                {
                    _rebindTimer = 1f;
                    Bind();
                }
            }

            Time.timeScale = _visible && _paused ? 0f : _visible ? _timeScale : 1f;
            TrackFrame();
        }

        private void OnDisable()
        {
            Time.timeScale = 1f;
        }

        private void OnDestroy()
        {
            Time.timeScale = 1f;
            if (_background != null) Destroy(_background);
        }

        private void TrackFrame()
        {
            float dt = Time.unscaledDeltaTime;
            _frameAcc += dt;
            _frameCount++;
            if (dt > _frameMax) _frameMax = dt;

            if (_frameAcc < 0.5f) return;
            _frameMsAvg = _frameAcc / _frameCount * 1000f;
            _frameMsMax = _frameMax * 1000f;
            _frameAcc = 0f;
            _frameMax = 0f;
            _frameCount = 0;
        }

        #region Binding

        private void Bind()
        {
            _slime = UnityEngine.Object.FindFirstObjectByType<Slime_PBF>();
            _controller = UnityEngine.Object.FindFirstObjectByType<ControllerTest>();
            _params.Clear();
            _groups.Clear();
            _bound = _slime != null;
            if (!_bound) return;

            AddParam(_slime, "gravity", FeelGroup, "重力", -10f, 10f,
                "每子步加到速度上的重力。越大越沉，0 会让史莱姆飘起来。");
            AddParam(_slime, "viscosityStrength", FeelGroup, "粘性", 0f, 100f,
                "邻居之间的速度混合强度。越大越稠、越不容易被扯散。");
            AddParam(_slime, "concentration", FeelGroup, "聚拢力", 0.1f, 100f,
                "受控团把粒子拉向中心的力度，同时决定跟随玩家速度的强度。");
            AddParam(_slime, "puddleConcentration", FeelGroup, "一滩保留比例", 0f, 1f,
                "非受控团保留的聚拢力比例。0 会摊成薄饼，一点就能保持厚度。");
            AddParam(_slime, "controllerRadiusScale", FeelGroup, "控制半径系数", 0.1f, 2f,
                "控制半径 = max(下限, 三个半轴之和 × 系数)。超出半径的粒子完全不受力。");
            AddParam(_slime, "controllerRadiusMin", FeelGroup, "控制半径下限", 0.1f, 4f,
                "控制半径的下限（模拟单位，粒子静止间距约 0.76）。");

            AddParam(_slime, "controlSwitchRatio", ControlGroup, "切换比例", 1f, 2f,
                "挑战者要近这么多倍才会被考虑。1 = 立刻跟随最近的团。");
            AddParam(_slime, "controlSwitchMargin", ControlGroup, "切换余量", 0f, 5f,
                "挑战者至少要近这么多（模拟单位）。0 关闭这一项。");
            AddParam(_slime, "controlSwitchDwell", ControlGroup, "切换冷却 (tick)", 0f, 120f,
                "两次自动切换之间的最小固定帧数。50 tick 约等于一秒。");

            AddParam(_slime, "threshold", SurfaceGroup, "等值面阈值", 0f, 5f,
                "Marching Cubes 的密度阈值。越低表面越鼓，越高越瘦。");
            AddParam(_slime, "useAnisotropic", SurfaceGroup, "各向异性", 0f, 1f,
                "按协方差拉伸 splat，表面更平滑；关闭更快但更颗粒。");
            AddParam(_slime, "dropletRadius", SurfaceGroup, "液滴半径", 0.25f, 0.9f,
                "落单粒子周围画出的液滴半径（模拟单位）。");
            AddParam(_slime, "ccaBoundsPadding", SurfaceGroup, "包围盒余量", 0f, 2f,
                "放大组件包围盒，用来补回过去在密度场上测量的半径。");

            AddParam(_slime, "substeps", PerfGroup, "求解子步", 1f, 4f,
                "每个固定帧的求解子步数。越少越软、越省。");
            AddParam(_slime, "surfaceInterval", PerfGroup, "表面间隔", 1f, 8f,
                "每隔多少个固定帧重建一次表面。");
            AddParam(_slime, "ccaInterval", PerfGroup, "连通分析间隔", 1f, 8f,
                "每隔多少个固定帧跑一次连通组件分析。");
            AddParam(_slime, "maxFaces", PerfGroup, "最多几张脸", 1f, 32f,
                "关闭“只给受控团画脸”时的脸上限。");

            AddParam(_slime, "renderMode", DebugGroup, "渲染模式", 0f, 2f, "F2 切换 CPU Marching Cubes 和 GPU 光线步进。");
            AddParam(_slime, "bubbleSpeed", DebugGroup, "气泡速度", 0f, 1f, "气泡上升速度。");
            AddParam(_slime, "eyesOnlyOnControlled", DebugGroup, "只给受控团画脸", 0f, 1f,
                "关掉后每个团都可能有一张脸。");
            AddParam(_slime, "gridDebug", DebugGroup, "显示网格块", 0f, 1f, "Scene 视图里画出密度网格块。");
            AddParam(_slime, "componentDebug", DebugGroup, "显示组件框", 0f, 1f, "Scene 视图里画出组件包围盒。");
            AddParam(_slime, "componentDebugMax", DebugGroup, "组件框上限", 0f, 512f,
                "最多画多少个组件框。标签只给有脸的团。");
            AddParam(_slime, "logControlSwitch", DebugGroup, "记录控制权切换", 0f, 1f, "每次切换打一条日志。");

            AddParam(_controller, "speed", PlayerGroup, "移动速度", 1f, 10f, "玩家刚体的水平速度。");
            AddParam(_controller, "jumpSpeed", PlayerGroup, "跳跃速度", 1f, 20f, "按空格时加的竖直速度。");

            // Anything added to the components later still shows up, just without a curated range.
            AddUnlisted(_slime, OtherGroup);
            AddUnlisted(_controller, OtherGroup);

            foreach (var param in _params)
                if (!_groups.Contains(param.Group))
                    _groups.Add(param.Group);
        }

        private void AddParam(object target, string fieldName, string group, string label, float min, float max, string tooltip)
        {
            if (target == null) return;

            var field = target.GetType().GetField(fieldName,
                BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
            if (field == null || !GmPresets.Supported(field.FieldType))
            {
                _status = "面板缺少字段 " + target.GetType().Name + "." + fieldName;
                return;
            }

            // A curated field that presets cannot capture would silently drop out of every saved
            // preset, so say so once instead of losing it later.
            if (!GmPresets.IsTunable(field) && WarnedFields.Add(target.GetType().Name + "." + fieldName))
                Debug.LogWarning($"[Slime GM] {target.GetType().Name}.{fieldName} 不在预设范围内，保存预设时会被跳过。");

            _params.Add(new Param
            {
                Target = target,
                Field = field,
                Group = group,
                Label = label,
                Min = min,
                Max = max,
                Tooltip = tooltip,
                DefaultText = GmPresets.ToText(field, target),
            });
        }

        private void AddUnlisted(object target, string group)
        {
            if (target == null) return;

            foreach (var field in GmPresets.TunableFields(target.GetType()))
            {
                bool listed = false;
                for (int i = 0; i < _params.Count; i++)
                {
                    if (_params[i].Target == target && _params[i].Field.Name == field.Name)
                    {
                        listed = true;
                        break;
                    }
                }
                if (listed) continue;

                var range = field.GetCustomAttribute<RangeAttribute>();
                var min = field.GetCustomAttribute<MinAttribute>();
                float lo = range != null ? range.min : min != null ? min.min : 0f;
                float hi = range != null ? range.max : GuessMax(field, target, lo);
                AddParam(target, field.Name, group, field.Name, lo, hi, "未列入面板的字段，范围是猜的。");
            }
        }

        private static float GuessMax(FieldInfo field, object target, float lo)
        {
            if (!GmPresets.TryParse(field, GmPresets.ToText(field, target), out object value)) return lo + 1f;
            // Bools and enums never reach the slider, so their bounds do not matter.
            float current = value is float f ? f : value is int i ? i : lo;
            return Mathf.Max(Mathf.Abs(current) * 3f, lo + 1f);
        }

        private void ResetGroup(string group)
        {
            int count = 0;
            foreach (var param in _params)
            {
                if (param.Group != group) continue;
                if (!GmPresets.TryParse(param.Field, param.DefaultText, out object value)) continue;
                param.Field.SetValue(param.Target, value);
                param.Edit = null;
                count++;
            }
            _status = group + " 已重置 " + count + " 项";
        }

        #endregion

        #region Presets

        private void RefreshPresetFiles()
        {
            _presetFiles.Clear();
            _presetFiles.AddRange(GmPresets.ListFiles());
            _presetFiles.Sort(StringComparer.OrdinalIgnoreCase);
        }

        private string BuildPresetJson(string label)
        {
            var preset = new GmPreset
            {
                label = label,
                savedAt = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss", Inv),
            };
            GmPresets.Capture(preset, GmPresets.SlimeType, _slime);
            GmPresets.Capture(preset, GmPresets.ControllerType, _controller);
            return GmPresets.ToJson(preset);
        }

        private void SavePreset(string rawName)
        {
            string name = string.IsNullOrWhiteSpace(rawName) ? "preset" : rawName.Trim();
            foreach (char c in Path.GetInvalidFileNameChars())
                name = name.Replace(c, '_');

            try
            {
                Directory.CreateDirectory(GmPresets.Folder);
                string path = Path.Combine(GmPresets.Folder, name + ".json");
                File.WriteAllText(path, BuildPresetJson(name), new UTF8Encoding(false));
                _status = "已保存 " + path;
            }
            catch (Exception e)
            {
                _status = "保存失败：" + e.Message;
            }
            RefreshPresetFiles();
        }

        private void LoadPreset(string path)
        {
            try
            {
                var preset = GmPresets.FromJson(File.ReadAllText(path));
                if (preset == null)
                {
                    _status = "预设读不出来：" + Path.GetFileName(path);
                    return;
                }

                int applied = GmPresets.Apply(preset, GmPresets.SlimeType, _slime);
                applied += GmPresets.Apply(preset, GmPresets.ControllerType, _controller);
                foreach (var param in _params) param.Edit = null;
                _status = "已应用 " + applied + " 个字段 <- " + Path.GetFileName(path);
            }
            catch (Exception e)
            {
                _status = "读取失败：" + e.Message;
            }
        }

        private void DeletePreset(string path)
        {
            try
            {
                File.Delete(path);
                _status = "已删除 " + Path.GetFileName(path);
            }
            catch (Exception e)
            {
                _status = "删除失败：" + e.Message;
            }
            RefreshPresetFiles();
        }

        #endregion

        #region Drawing

        private void OnGUI()
        {
            if (!_visible) return;
            EnsureStyles();
            windowRect = GUILayout.Window(GetInstanceID(), windowRect, DrawWindow,
                "  Slime GM  ·  " + toggleKey + " 开关", _windowStyle);
            ClampWindow();
        }

        /// <summary>
        /// Keeps the window inside the game view. The default size is taller than a small game view,
        /// and a window dragged off screen cannot be dragged back without this.
        /// </summary>
        private void ClampWindow()
        {
            windowRect.width = Mathf.Min(windowRect.width, Mathf.Max(240f, Screen.width - 8f));
            windowRect.height = Mathf.Min(windowRect.height, Mathf.Max(200f, Screen.height - 8f));
            windowRect.x = Mathf.Clamp(windowRect.x, 0f, Mathf.Max(0f, Screen.width - windowRect.width));
            windowRect.y = Mathf.Clamp(windowRect.y, 0f, Mathf.Max(0f, Screen.height - windowRect.height));
        }

        private void EnsureStyles()
        {
            if (_windowStyle != null) return;

            _background = new Texture2D(1, 1) { hideFlags = HideFlags.DontSave };
            _background.SetPixel(0, 0, new Color(0.09f, 0.10f, 0.12f, 0.95f));
            _background.Apply();

            _windowStyle = new GUIStyle(GUI.skin.window);
            _windowStyle.normal.background = _background;
            _windowStyle.normal.textColor = new Color(0.92f, 0.95f, 1f);
            _windowStyle.fontSize = 13;
            _windowStyle.fontStyle = FontStyle.Bold;
            _windowStyle.padding = new RectOffset(10, 10, 24, 10);

            _headerStyle = new GUIStyle(GUI.skin.label);
            _headerStyle.fontStyle = FontStyle.Bold;
            _headerStyle.normal.textColor = new Color(0.55f, 0.85f, 1f);

            _rowStyle = new GUIStyle(GUI.skin.label);
            _rowStyle.normal.textColor = new Color(0.88f, 0.90f, 0.94f);
            _rowStyle.alignment = TextAnchor.MiddleLeft;

            _valueStyle = new GUIStyle(GUI.skin.textField);
            _valueStyle.alignment = TextAnchor.MiddleRight;

            _hintStyle = new GUIStyle(GUI.skin.label);
            _hintStyle.fontSize = 11;
            _hintStyle.wordWrap = true;
            _hintStyle.normal.textColor = new Color(0.68f, 0.73f, 0.80f);
        }

        private void DrawWindow(int id)
        {
            if (!_bound || _slime == null)
            {
                GUILayout.Label("场景里找不到 Slime_PBF。", _rowStyle);
                GUI.DragWindow(new Rect(0f, 0f, windowRect.width, 24f));
                return;
            }

            _scroll = GUILayout.BeginScrollView(_scroll, false, false);
            DrawStats();
            DrawActions();
            DrawTime();
            DrawParams();
            DrawPresets();
            GUILayout.EndScrollView();

            if (!string.IsNullOrEmpty(_status))
                GUILayout.Label(_status, _hintStyle);

            GUI.DragWindow(new Rect(0f, 0f, windowRect.width, 24f));
        }

        private void Section(string title)
        {
            GUILayout.Space(6f);
            GUILayout.Label(title, _headerStyle);
        }

        private void InfoRow(string label, string value)
        {
            GUILayout.BeginHorizontal();
            GUILayout.Label(label, _rowStyle, GUILayout.Width(64f));
            GUILayout.Label(value, _rowStyle, GUILayout.ExpandWidth(true));
            GUILayout.EndHorizontal();
        }

        private void SliderRow(string label, ref float value, float min, float max)
        {
            GUILayout.BeginHorizontal();
            GUILayout.Label(label, _rowStyle, GUILayout.Width(150f));
            float next = GUILayout.HorizontalSlider(value, min, max, GUILayout.ExpandWidth(true));
            GUILayout.Label(next.ToString("0.##", Inv), _rowStyle, GUILayout.Width(52f));
            GUILayout.EndHorizontal();
            value = next;
        }

        private void DrawStats()
        {
            Section("状态");
            float fps = _frameMsAvg > 0.01f ? 1000f / _frameMsAvg : 0f;
            InfoRow("帧时间", string.Format(Inv, "{0:0.00} ms 均值 / {1:0.00} ms 峰值  ({2:0} fps)",
                _frameMsAvg, _frameMsMax, fps));
            InfoRow("粒子", string.Format(Inv, "{0}  团 {1}  受控团 {2}",
                _slime.ParticleCount, _slime.ComponentCount, _slime.ControlledParticleCount));
            InfoRow("CPU / 物理步", string.Format(Inv, "合计 {0:F2} ms   表面 {1:F2} ms",
                _slime.FixedCpuMs, _slime.SurfaceCpuMs));
            if (_slime.ActiveRenderMode == Slime_PBF.RenderMode.GpuSurface)
                InfoRow("GPU 表面", $"块 {_slime.blockNum} / {GpuSlimeSurface.Capacity}   计时仅含提交");
            else if (_slime.ActiveRenderMode == Slime_PBF.RenderMode.Surface)
                InfoRow("CPU MC", $"块 {_slime.blockNum} / {_slime.GridCapacity}  顶点 {_slime.MeshVertexCount}");
            else InfoRow("粒子", "已跳过表面重建");
            InfoRow("其他", string.Format(Inv, "气泡 {0}  脸 {1}  聚拢 {2}",
                _slime.bubblesNum, _slime.FaceCount, _slime.Gathering ? "开" : "关"));
        }

        private void DrawActions()
        {
            Section("动作");
            Vector3 center = _slime.trans != null ? _slime.trans.position : Vector3.zero;

            SliderRow("打散范围", ref _scatterExtent, 1f, 30f);
            SliderRow("打散速度", ref _scatterSpeed, 0f, 80f);
            if (GUILayout.Button("打散（以玩家为中心）"))
            {
                _slime.Scatter(center, _scatterExtent, _scatterSpeed, _scatterSeed++);
                _status = "已打散";
            }

            SliderRow("冲击半径", ref _impulseRadius, 0.5f, 20f);
            SliderRow("冲击强度", ref _impulseStrength, 0f, 120f);
            if (GUILayout.Button("冲击波（以玩家为中心）"))
                _slime.AddRadialImpulse(center, _impulseRadius, _impulseStrength);

            GUILayout.BeginHorizontal();
            if (GUILayout.Button("聚拢 (P)")) _slime.RequestGather();
            if (GUILayout.Button("就近接管 (R)")) _slime.RequestControlToNearest();
            if (GUILayout.Button("重置粒子")) _slime.ResetParticles();
            GUILayout.EndHorizontal();
        }

        private void DrawTime()
        {
            Section("时间");
            bool paused = GUILayout.Toggle(_paused, "暂停模拟", GUILayout.Width(120f));
            if (paused != _paused)
            {
                _paused = paused;
                _status = _paused ? "已暂停" : "已继续";
            }
            SliderRow("时间倍率", ref _timeScale, 0.05f, 2f);
            GUILayout.Label(string.Format(Inv, "timeScale {0:0.##}  fixedDeltaTime {1:0.####}",
                Time.timeScale, Time.fixedDeltaTime), _hintStyle);
        }

        private void DrawParams()
        {
            Section("参数");
            foreach (string group in _groups)
            {
                bool closed = _closed.Contains(group);
                GUILayout.BeginHorizontal();
                if (GUILayout.Button((closed ? "▶ " : "▼ ") + group, _headerStyle, GUILayout.ExpandWidth(true)))
                {
                    if (closed) _closed.Remove(group);
                    else _closed.Add(group);
                    closed = !closed;
                }
                if (GUILayout.Button("重置", GUILayout.Width(52f))) ResetGroup(group);
                GUILayout.EndHorizontal();
                if (closed) continue;

                foreach (var param in _params)
                    if (param.Group == group)
                        DrawParam(param);
            }
        }

        private void DrawParam(Param param)
        {
            Type type = param.Field.FieldType;
            GUILayout.BeginHorizontal();
            GUILayout.Label(new GUIContent(param.Label, param.Tooltip), _rowStyle, GUILayout.Width(150f));

            if (type == typeof(float))
            {
                float value = (float)param.Field.GetValue(param.Target);
                float slid = GUILayout.HorizontalSlider(value, param.Min, param.Max, GUILayout.ExpandWidth(true));
                if (slid != value)
                {
                    param.Field.SetValue(param.Target, slid);
                    param.Edit = null;
                }
                else
                {
                    string shown = value.ToString("0.###", Inv);
                    string edited = GUILayout.TextField(param.Edit ?? shown, _valueStyle, GUILayout.Width(62f));
                    if (edited != (param.Edit ?? shown))
                    {
                        param.Edit = edited;
                        if (float.TryParse(edited, NumberStyles.Float, Inv, out float parsed))
                            param.Field.SetValue(param.Target, Mathf.Clamp(parsed, param.Min, param.Max));
                    }
                }
            }
            else if (type == typeof(int))
            {
                int value = (int)param.Field.GetValue(param.Target);
                int slid = Mathf.RoundToInt(GUILayout.HorizontalSlider(value, param.Min, param.Max, GUILayout.ExpandWidth(true)));
                if (slid != value)
                {
                    param.Field.SetValue(param.Target, slid);
                    param.Edit = null;
                }
                else
                {
                    string shown = value.ToString(Inv);
                    string edited = GUILayout.TextField(param.Edit ?? shown, _valueStyle, GUILayout.Width(62f));
                    if (edited != (param.Edit ?? shown))
                    {
                        param.Edit = edited;
                        if (int.TryParse(edited, NumberStyles.Integer, Inv, out int parsed))
                            param.Field.SetValue(param.Target, Mathf.Clamp(parsed, (int)param.Min, (int)param.Max));
                    }
                }
            }
            else if (type == typeof(bool))
            {
                bool value = (bool)param.Field.GetValue(param.Target);
                bool next = GUILayout.Toggle(value, GUIContent.none, GUILayout.Width(24f));
                if (next != value) param.Field.SetValue(param.Target, next);
                GUILayout.FlexibleSpace();
            }
            else if (type.IsEnum)
            {
                string[] names = Enum.GetNames(type);
                string current = param.Field.GetValue(param.Target).ToString();
                for (int i = 0; i < names.Length; i++)
                {
                    bool on = names[i] == current;
                    string label = type == typeof(Slime_PBF.RenderMode)
                        ? (i == 0 ? "粒子" : i == 1 ? "CPU MC" : "GPU") : names[i];
                    if (GUILayout.Toggle(on, label, "Button", GUILayout.Width(76f)) && !on)
                    {
                        param.Field.SetValue(param.Target, Enum.Parse(type, names[i]));
                        break;
                    }
                }
            }

            GUILayout.EndHorizontal();
        }

        private void DrawPresets()
        {
            Section("预设");
            GUILayout.BeginHorizontal();
            GUILayout.Label("名称", _rowStyle, GUILayout.Width(44f));
            _presetName = GUILayout.TextField(_presetName, GUILayout.ExpandWidth(true));
            if (GUILayout.Button("保存", GUILayout.Width(60f))) SavePreset(_presetName);
            GUILayout.EndHorizontal();

            GUILayout.BeginHorizontal();
            if (GUILayout.Button("复制当前参数为 JSON"))
            {
                GUIUtility.systemCopyBuffer = BuildPresetJson("clipboard");
                _status = "已复制到剪贴板";
            }
            if (GUILayout.Button("刷新列表", GUILayout.Width(80f))) RefreshPresetFiles();
            GUILayout.EndHorizontal();

            if (_presetFiles.Count == 0)
                GUILayout.Label("还没有预设。目录：" + GmPresets.Folder, _hintStyle);

            foreach (string file in _presetFiles)
            {
                GUILayout.BeginHorizontal();
                GUILayout.Label(Path.GetFileNameWithoutExtension(file), _rowStyle, GUILayout.ExpandWidth(true));
                if (GUILayout.Button("应用", GUILayout.Width(52f))) LoadPreset(file);
                if (GUILayout.Button("删除", GUILayout.Width(52f))) DeletePreset(file);
                GUILayout.EndHorizontal();
            }

            GUILayout.Label("调好的数值在退出 Play 后会被还原：用菜单 Slime/GM/把预设应用到场景 落回场景。",
                _hintStyle);
        }

        #endregion
    }
}
