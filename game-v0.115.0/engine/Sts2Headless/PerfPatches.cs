using System.Reflection;
using System.Runtime.CompilerServices;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;

namespace Sts2Headless;

/// <summary>
/// 只影响速度、不改变结果的补丁。
/// CombatState.Creatures / PlayerCreatures / Players 每次读取都用 LINQ 拼一份新列表，而游戏遍历钩子时会反复读取，
/// 剖析显示占战斗模拟一半以上的时间。这里在生物列表（顺序和成员）不变时返回同一份快照，变化后重建。
/// 原实现返回的也是快照，调用方拿到后不会再随战斗状态变化，所以语义相同。
/// </summary>
public static class PerfPatches
{
    sealed class Cache
    {
        public Creature[] Allies = Array.Empty<Creature>(), Enemies = Array.Empty<Creature>();
        public IReadOnlyList<Creature>? Creatures, PlayerCreatures;
        public IReadOnlyList<Player>? Players;
    }

    static readonly ConditionalWeakTable<CombatState, Cache> Caches = new();
    static readonly AccessTools.FieldRef<CombatState, List<Creature>> AlliesRef = AccessTools.FieldRefAccess<CombatState, List<Creature>>("_allies");
    static readonly AccessTools.FieldRef<CombatState, List<Creature>> EnemiesRef = AccessTools.FieldRefAccess<CombatState, List<Creature>>("_enemies");

    public static void Install(Harmony h)
    {
        void P(string prop, string prefix) =>
            GameCompat.Patch(h, GameCompat.Getter(typeof(CombatState), prop, "战斗状态的生物列表提速"), $"CombatState.{prop}",
                prefix: GameCompat.Own(typeof(PerfPatches), prefix));
        P(nameof(CombatState.Creatures), nameof(CreaturesPrefix));
        P(nameof(CombatState.PlayerCreatures), nameof(PlayerCreaturesPrefix));
        P(nameof(CombatState.Players), nameof(PlayersPrefix));
        if (Environment.GetEnvironmentVariable("STS2_NO_PERF_HOOKS") == null) HookListenerPool.Install(h);
        SlugifyCache.Install(h);
    }

    static Cache Valid(CombatState cs)
    {
        var c = Caches.GetOrCreateValue(cs);
        var allies = AlliesRef(cs);
        var enemies = EnemiesRef(cs);
        if (c.Creatures == null || !Same(c.Allies, allies) || !Same(c.Enemies, enemies))
        {
            c.Allies = allies.ToArray();
            c.Enemies = enemies.ToArray();
            c.Creatures = c.Allies.Concat(c.Enemies).ToList();
            c.PlayerCreatures = c.Creatures.Where(x => x.IsPlayer).ToList();
            c.Players = c.PlayerCreatures.Select(x => x.Player!).ToList();
        }
        return c;
    }

    static bool Same(Creature[] snapshot, List<Creature> current)
    {
        if (snapshot.Length != current.Count) return false;
        for (int i = 0; i < snapshot.Length; i++)
            if (!ReferenceEquals(snapshot[i], current[i])) return false;
        return true;
    }

    static bool CreaturesPrefix(CombatState __instance, ref IReadOnlyList<Creature> __result) { __result = Valid(__instance).Creatures!; return false; }
    static bool PlayerCreaturesPrefix(CombatState __instance, ref IReadOnlyList<Creature> __result) { __result = Valid(__instance).PlayerCreatures!; return false; }
    static bool PlayersPrefix(CombatState __instance, ref IReadOnlyList<Player> __result) { __result = Valid(__instance).Players!; return false; }
}

/// <summary>
/// Clean-room freeze cache for CombatState.IterateHookListeners and RunState.IterateHookListeners during
/// Observation.Encode (when Observation.Frozen is true and game state is read-only).
/// Does not restate any game method; simply caches the materialized listener list per FrozenEpoch via Harmony
/// Prefix/Postfix so repeated hook queries within a single observation frame reuse the exact same sequence.
/// ThreadStatic caches are automatically skipped by ClonePolicy.SkipStatic.
/// </summary>
public static class HookListenerPool
{
    public static bool Enabled = true;
    public static bool FreezeEnabled = true;
    public static bool Installed { get; private set; }

    sealed class CombatSlot
    {
        public int Epoch = -1;
        public object? Instance;
        public readonly List<AbstractModel> Items = new(128);
        public bool Building;
    }

    sealed class RunSlot
    {
        public int Epoch = -1;
        public object? Instance;
        public object? Arg;
        public readonly List<AbstractModel> Items = new(128);
        public bool Building;
    }

    [ThreadStatic] static CombatSlot? _combat;
    [ThreadStatic] static RunSlot? _run;

    internal static void Install(Harmony h)
    {
        var cm = GameCompat.Method(typeof(CombatState), "IterateHookListeners", "战斗钩子监听者缓存（提速）", Type.EmptyTypes);
        var rm = GameCompat.Method(typeof(RunState), "IterateHookListeners", "整局钩子监听者缓存（提速）", new[] { typeof(CombatState) })
            ?? GameCompat.Method(typeof(RunState), "IterateHookListeners", "整局钩子监听者缓存（提速）", new[] { typeof(ICombatState) });
        if (cm == null || rm == null) return;
        GameCompat.Patch(h, cm, "CombatState.IterateHookListeners",
            prefix: GameCompat.Own(typeof(HookListenerPool), nameof(CombatPre)),
            postfix: GameCompat.Own(typeof(HookListenerPool), nameof(CombatPost)));
        GameCompat.Patch(h, rm, "RunState.IterateHookListeners",
            prefix: GameCompat.Own(typeof(HookListenerPool), nameof(RunPre)),
            postfix: GameCompat.Own(typeof(HookListenerPool), nameof(RunPost)));
        Installed = true;
    }

    static bool CombatPre(CombatState __instance, ref IEnumerable<AbstractModel> __result, out bool __state)
    {
        __state = false;
        if (!Enabled || !FreezeEnabled || !Observation.Frozen) return true;
        var slot = _combat ??= new CombatSlot();
        if (slot.Building) return true;
        int ep = Observation.FrozenEpoch;
        if (slot.Epoch == ep && ReferenceEquals(slot.Instance, __instance))
        {
            __result = slot.Items;
            return false;
        }
        __state = true;
        return true;
    }

    static void CombatPost(CombatState __instance, ref IEnumerable<AbstractModel> __result, bool __state)
    {
        if (!__state || !Enabled || !FreezeEnabled || !Observation.Frozen || __result == null) return;
        var slot = _combat ??= new CombatSlot();
        if (slot.Building) return;
        slot.Building = true;
        try
        {
            slot.Epoch = -1;
            slot.Items.Clear();
            foreach (var item in __result) slot.Items.Add(item);
            slot.Instance = __instance;
            slot.Epoch = Observation.FrozenEpoch;
            __result = slot.Items;
        }
        finally
        {
            slot.Building = false;
        }
    }

    static bool RunPre(RunState __instance, object? __0, ref IEnumerable<AbstractModel> __result, out bool __state)
    {
        __state = false;
        if (!Enabled || !FreezeEnabled || !Observation.Frozen) return true;
        var slot = _run ??= new RunSlot();
        if (slot.Building) return true;
        int ep = Observation.FrozenEpoch;
        if (slot.Epoch == ep && ReferenceEquals(slot.Instance, __instance) && ReferenceEquals(slot.Arg, __0))
        {
            __result = slot.Items;
            return false;
        }
        __state = true;
        return true;
    }

    static void RunPost(RunState __instance, object? __0, ref IEnumerable<AbstractModel> __result, bool __state)
    {
        if (!__state || !Enabled || !FreezeEnabled || !Observation.Frozen || __result == null) return;
        var slot = _run ??= new RunSlot();
        if (slot.Building) return;
        slot.Building = true;
        try
        {
            slot.Epoch = -1;
            slot.Items.Clear();
            foreach (var item in __result) slot.Items.Add(item);
            slot.Instance = __instance;
            slot.Arg = __0;
            slot.Epoch = Observation.FrozenEpoch;
            __result = slot.Items;
        }
        finally
        {
            slot.Building = false;
        }
    }
}

/// <summary>
/// StringHelper.Slugify 的结果缓存（2026-11-16，引擎提速）。ModelDb.Power&lt;T&gt;() / Card&lt;T&gt;() / Relic&lt;T&gt;() 每次都按类型名重算模型 ID
/// （ModelDb.GetId → GetCategory、GetEntry → Slugify：三遍正则替换），卡牌的能力数值预览（PowerVar.UpdateCardPreview）、施加能力等处处在调，
/// 剖析里观测编码有约 7% 花在这里。Slugify 只看输入的字符串（正则替换与 ToUpperInvariant，与文化、局面无关），同样的输入结果相同，
/// 所以按输入记下结果（线程静态，最多 4096 项；调用处传的都是类型名、枚举名这类有限的字符串）。唯一的差别是同样的输入返回同一个字符串实例，
/// 游戏按值比较字符串，不受影响。SlugifyCache.Enabled 运行时开关（bench-encode --ab slug 用）。
/// </summary>
public static class SlugifyCache
{
    [ThreadStatic] static Dictionary<string, string>? _cache;
    public static bool Enabled = true;

    internal static void Install(Harmony h)
    {
        var m = GameCompat.Method(typeof(MegaCrit.Sts2.Core.Helpers.StringHelper), nameof(MegaCrit.Sts2.Core.Helpers.StringHelper.Slugify), "模型 ID 的字符串转换缓存（提速）", new[] { typeof(string) });
        GameCompat.Patch(h, m, "StringHelper.Slugify", prefix: GameCompat.Own(typeof(SlugifyCache), nameof(Pre)), postfix: GameCompat.Own(typeof(SlugifyCache), nameof(Post)));
    }

    static bool Pre(string txt, ref string __result, out bool __state)
    {
        __state = false;
        if (!Enabled || txt == null) return true;
        if ((_cache ??= new Dictionary<string, string>()).TryGetValue(txt, out var r)) { __result = r; __state = true; return false; }
        return true;
    }

    static void Post(string txt, string __result, bool __state)
    {
        if (__state || !Enabled || txt == null || __result == null) return;
        var c = _cache ??= new Dictionary<string, string>();
        if (c.Count < 4096) c[txt] = __result;
    }
}
