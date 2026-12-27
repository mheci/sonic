using SonicStudio.Core.Models;

namespace SonicStudio.Core.Catalog;

public static class VramFitCalculator
{
    public const double DefaultRtx4060VramGiB = 8.0;

    public static HardwareFitEstimate Estimate(
        long weightBytes,
        double targetVramGiB = DefaultRtx4060VramGiB,
        bool isGemma4PleModel = false,
        long mmprojBytes = 0,
        long mtpBytes = 0)
    {
        double weightGiB = Math.Max(0.0, weightBytes / (1024.0 * 1024.0 * 1024.0));
        double extrasGiB = Math.Max(0.0, (mmprojBytes + mtpBytes) / (1024.0 * 1024.0 * 1024.0));
        // Reserve ~2.40 GiB for Windows 11 WDDM desktop (~1.20 GiB) + CUDA runtime/cuBLAS/compute (~0.85 GiB) + KV cache (~0.35 GiB)
        double kvAndRuntimeGiB = 2.40;
        double usableVramGiB = Math.Max(1.0, targetVramGiB - kvAndRuntimeGiB);

        if (weightBytes <= 0)
        {
            return new HardwareFitEstimate(
                VramFitTier.GpuOnly,
                "Check Files",
                "Inspect file list to calculate exact VRAM fit",
                0.0,
                kvAndRuntimeGiB,
                targetVramGiB);
        }

        // Gemma 4 E4B PLE table (~43.6% of GGUF) streams cleanly from pinned RAM or NVMe
        double activeComputeGiB = isGemma4PleModel ? weightGiB * 0.564 : weightGiB;
        double totalFullVram = weightGiB + extrasGiB;
        double totalSmartVram = activeComputeGiB + extrasGiB;

        if (totalFullVram <= usableVramGiB)
        {
            return new HardwareFitEstimate(
                VramFitTier.GpuOnly,
                "GPU-Only",
                $"Fits 100% in {targetVramGiB:0.#} GB VRAM ({totalFullVram:0.2} GiB + KV)",
                weightGiB,
                kvAndRuntimeGiB,
                targetVramGiB);
        }

        if (totalSmartVram <= usableVramGiB || weightGiB <= targetVramGiB * 2.2)
        {
            return new HardwareFitEstimate(
                VramFitTier.GpuPlusRam,
                "GPU+RAM",
                isGemma4PleModel
                    ? $"Compute in VRAM ({activeComputeGiB:0.2} GiB) + PLE in Pinned RAM"
                    : $"Hot layers in {targetVramGiB:0.#} GB VRAM + spillover in Pinned RAM",
                weightGiB,
                kvAndRuntimeGiB,
                targetVramGiB);
        }

        if (weightGiB <= targetVramGiB * 8.0)
        {
            return new HardwareFitEstimate(
                VramFitTier.GpuPlusNvme,
                "GPU+NVMe",
                $"3-Tier NVMe streaming ({weightGiB:0.1} GiB weights -> QD=16 Direct I/O)",
                weightGiB,
                kvAndRuntimeGiB,
                targetVramGiB);
        }

        return new HardwareFitEstimate(
            VramFitTier.ExceedsBudget,
            "GPU+NVMe XL",
            $"Oversized ({weightGiB:0.1} GiB) — requires GPU+RAM+NVMe streaming",
            weightGiB,
            kvAndRuntimeGiB,
            targetVramGiB);
    }

    public static string DetectQuantization(string fileName)
    {
        string upper = fileName.ToUpperInvariant();
        string[] known =
        [
            "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M",
            "IQ3_XXS", "IQ3_XS", "IQ3_S", "IQ3_M", "IQ4_XS", "IQ4_NL",
            "Q2_K_L", "Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L",
            "Q4_K_S", "Q4_K_M", "Q4_K_L", "Q4_K", "Q4_0", "Q4_1",
            "Q5_K_S", "Q5_K_M", "Q5_K_L", "Q5_K", "Q5_0",
            "Q6_K_L", "Q6_K", "Q8_0", "FP8", "BF16", "F16", "F32"
        ];
        foreach (string q in known)
        {
            if (upper.Contains(q, StringComparison.Ordinal))
            {
                return q;
            }
        }
        if (upper.EndsWith(".SAFETENSORS", StringComparison.Ordinal)) return "BF16";
        return "UNKNOWN";
    }

    public static bool IsGemma4Repo(string repoId, IReadOnlyList<string>? tags = null)
    {
        if (repoId.Contains("gemma-4", StringComparison.OrdinalIgnoreCase)
            || repoId.Contains("gemma4", StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }
        return tags is not null && tags.Any(t =>
            t.Equals("gemma4", StringComparison.OrdinalIgnoreCase)
            || t.Contains("gemma-4", StringComparison.OrdinalIgnoreCase));
    }
}
