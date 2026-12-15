#if UNITY_EDITOR
using System.IO;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

namespace Slime.EditorTools
{
    /// <summary>
    /// Replays a preset saved by the GM panel onto the scene components. Values tuned in play mode
    /// are reverted when play mode ends, so the panel saves them to JSON and this menu writes them
    /// back while the scene is editable. Undo reverts the whole thing in one step.
    /// </summary>
    public static class SlimeGmPresetMenu
    {
        [MenuItem("Slime/GM/把预设应用到场景...")]
        private static void ApplyToScene()
        {
            string file = EditorUtility.OpenFilePanel("选择 GM 预设", GmPresets.Folder, "json");
            if (string.IsNullOrEmpty(file)) return;

            var preset = GmPresets.FromJson(File.ReadAllText(file));
            if (preset == null)
            {
                EditorUtility.DisplayDialog("Slime GM", "这个预设文件读不出来。", "好");
                return;
            }

            var slime = Object.FindFirstObjectByType<Slime_PBF>();
            var controller = Object.FindFirstObjectByType<ControllerTest>();
            if (slime == null && controller == null)
            {
                EditorUtility.DisplayDialog("Slime GM", "当前场景里找不到 Slime_PBF 或 ControllerTest。", "好");
                return;
            }

            int applied = 0;
            if (slime != null)
            {
                Undo.RecordObject(slime, "Apply GM preset");
                applied += GmPresets.Apply(preset, GmPresets.SlimeType, slime);
                EditorUtility.SetDirty(slime);
                EditorSceneManager.MarkSceneDirty(slime.gameObject.scene);
            }
            if (controller != null)
            {
                Undo.RecordObject(controller, "Apply GM preset");
                applied += GmPresets.Apply(preset, GmPresets.ControllerType, controller);
                EditorUtility.SetDirty(controller);
                EditorSceneManager.MarkSceneDirty(controller.gameObject.scene);
            }

            Debug.Log($"[Slime GM] 已从 {Path.GetFileName(file)} 应用 {applied} 个字段。记得保存场景。");
        }

        [MenuItem("Slime/GM/打开预设文件夹")]
        private static void OpenPresetFolder()
        {
            Directory.CreateDirectory(GmPresets.Folder);
            EditorUtility.RevealInFinder(GmPresets.Folder);
        }
    }
}
#endif
