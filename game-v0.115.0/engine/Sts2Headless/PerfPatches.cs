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
    [ThreadStatic] static CombatState? _lastCs;
    [ThreadStatic] static Cache? _lastCache;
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
        ModelIdCache.Install(h);
    }

    static Cache Valid(CombatState cs)
    {
        Cache c;
        if (ReferenceEquals(cs, _lastCs)) c = _lastCache!;
        else { c = Caches.GetOrCreateValue(cs); _lastCs = cs; _lastCache = c; }
        var allies = AlliesRef(cs);
        var enemies = EnemiesRef(cs);
        if (c.Creatures == null || !Same(c.Allies, allies) || !Same(c.Enemies, enemies))
        {
            c.Allies = allies.ToArray();
            c.Enemies = enemies.ToArray();
            var all = new List<Creature>(c.Allies.Length + c.Enemies.Length);
            all.AddRange(c.Allies);
            all.AddRange(c.Enemies);
            var pcs = new List<Creature>(c.Allies.Length);
            var pls = new List<Player>(c.Allies.Length);
            for (int i = 0; i < all.Count; i++)
                if (all[i].IsPlayer) { pcs.Add(all[i]); pls.Add(all[i].Player!); }
            c.Creatures = all;
            c.PlayerCreatures = pcs;
            c.Players = pls;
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
/// Clean-room freeze cache and virtual-override dispatch filter for CombatState.IterateHookListeners and
/// RunState.IterateHookListeners.
/// Does not restate any game method: wraps IterateHookListeners and Hook.* via Harmony Prefix/Postfix/Finalizer,
/// caching frozen listener lists per FrozenEpoch and skipping AbstractModel instances whose runtime type does
/// not override any of the AbstractModel hook virtual methods called by the active Hook.* method (discovered
/// automatically from IL metadata at startup).
/// ThreadStatic caches are automatically skipped by ClonePolicy.SkipStatic.
/// </summary>
public static class HookListenerPool
{
    public static bool Enabled = true;
    public static bool FreezeEnabled = true;
    public static bool FilterEnabled = true;
    public static bool Installed { get; private set; }

    const int MaxHooks = 128;

    sealed class CombatSlot
    {
        public int Epoch = -1;
        public object? Instance;
        public readonly List<AbstractModel> Items = new(128);
        public readonly List<AbstractModel>[] Filtered = new List<AbstractModel>[MaxHooks];
        public readonly int[] FilteredEpoch = new int[MaxHooks];
        public bool Building;

        public CombatSlot() { Array.Fill(FilteredEpoch, -1); }

        public IEnumerable<AbstractModel> GetFiltered(int hookId, int ep)
        {
            if (FilteredEpoch[hookId] == ep)
            {
                var cached = Filtered[hookId];
                return cached.Count == 0 ? Array.Empty<AbstractModel>() : cached;
            }
            var dst = Filtered[hookId] ??= new List<AbstractModel>(8);
            dst.Clear();
            var src = Items;
            for (int i = 0; i < src.Count; i++)
            {
                var m = src[i];
                if (HookDispatchFilter.Matches(m, hookId)) dst.Add(m);
            }
            FilteredEpoch[hookId] = ep;
            return dst.Count == 0 ? Array.Empty<AbstractModel>() : dst;
        }
    }

    sealed class RunSlot
    {
        public int Epoch = -1;
        public object? Instance;
        public object? Arg;
        public readonly List<AbstractModel> Items = new(128);
        public readonly List<AbstractModel>[] Filtered = new List<AbstractModel>[MaxHooks];
        public readonly int[] FilteredEpoch = new int[MaxHooks];
        public bool Building;

        public RunSlot() { Array.Fill(FilteredEpoch, -1); }

        public IEnumerable<AbstractModel> GetFiltered(int hookId, int ep)
        {
            if (FilteredEpoch[hookId] == ep)
            {
                var cached = Filtered[hookId];
                return cached.Count == 0 ? Array.Empty<AbstractModel>() : cached;
            }
            var dst = Filtered[hookId] ??= new List<AbstractModel>(8);
            dst.Clear();
            var src = Items;
            for (int i = 0; i < src.Count; i++)
            {
                var m = src[i];
                if (HookDispatchFilter.Matches(m, hookId)) dst.Add(m);
            }
            FilteredEpoch[hookId] = ep;
            return dst.Count == 0 ? Array.Empty<AbstractModel>() : dst;
        }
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
        if (Environment.GetEnvironmentVariable("STS2_NO_HOOK_FILTER") == null)
            HookDispatchFilter.Install(h, cm, rm);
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
            int hookId = FilterEnabled ? HookDispatchFilter.ActiveHookSlot - 1 : -1;
            __result = hookId >= 0 ? slot.GetFiltered(hookId, ep) : slot.Items;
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
            int ep = Observation.FrozenEpoch;
            slot.Epoch = ep;
            int hookId = FilterEnabled ? HookDispatchFilter.ActiveHookSlot - 1 : -1;
            __result = hookId >= 0 ? slot.GetFiltered(hookId, ep) : slot.Items;
        }
        finally { slot.Building = false; }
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
            int hookId = FilterEnabled ? HookDispatchFilter.ActiveHookSlot - 1 : -1;
            __result = hookId >= 0 ? slot.GetFiltered(hookId, ep) : slot.Items;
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
            int ep = Observation.FrozenEpoch;
            slot.Epoch = ep;
            int hookId = FilterEnabled ? HookDispatchFilter.ActiveHookSlot - 1 : -1;
            __result = hookId >= 0 ? slot.GetFiltered(hookId, ep) : slot.Items;
        }
        finally { slot.Building = false; }
    }
}

/// <summary>
/// Clean-room IL-metadata-driven hook listener filter.
/// Inspects MegaCrit.Sts2.Core.Hooks.Hook static methods once at startup to discover which virtual methods on
/// AbstractModel each Hook.* method calls, then caches a per-Type override bitmask so IterateHookListeners only
/// yields listeners that actually override at least one relevant AbstractModel method.
/// All Hook.* methods keep executing their original game code untouched.
/// </summary>
static class HookDispatchFilter
{
    const int MaxHooks = 128;

    [ThreadStatic] internal static int ActiveHookSlot; // 0 = unfiltered, 1..MaxHooks = hookId + 1
    [ThreadStatic] static Dictionary<Type, (ulong lo, ulong hi)>? _typeMasks;

    static MethodInfo[][] _hookVirtuals = Array.Empty<MethodInfo[]>();
    static int _hookCount;

    struct Z { }
    struct O { }

    static class SyncGate<B6, B5, B4, B3, B2, B1, B0>
    {
        static readonly int Slot = 1 + (
            (typeof(B6) == typeof(O) ? 64 : 0) | (typeof(B5) == typeof(O) ? 32 : 0) | (typeof(B4) == typeof(O) ? 16 : 0) |
            (typeof(B3) == typeof(O) ? 8 : 0) | (typeof(B2) == typeof(O) ? 4 : 0) | (typeof(B1) == typeof(O) ? 2 : 0) |
            (typeof(B0) == typeof(O) ? 1 : 0));

        public static void Pre(out int __state)
        {
            if (!Observation.Frozen) { __state = -1; return; }
            __state = ActiveHookSlot;
            ActiveHookSlot = Slot;
        }

        public static Exception? Final(Exception? __exception, int __state)
        {
            if (__state >= 0) ActiveHookSlot = __state;
            return __exception;
        }
    }

    static class UnfilteredGate
    {
        public static void Pre(out int __state)
        {
            if (!Observation.Frozen) { __state = -1; return; }
            __state = ActiveHookSlot;
            ActiveHookSlot = 0;
        }

        public static Exception? Final(Exception? __exception, int __state)
        {
            if (__state >= 0) ActiveHookSlot = __state;
            return __exception;
        }
    }

    static Type GateType(int id) => typeof(SyncGate<,,,,,,>).MakeGenericType(
        (id & 64) != 0 ? typeof(O) : typeof(Z),
        (id & 32) != 0 ? typeof(O) : typeof(Z),
        (id & 16) != 0 ? typeof(O) : typeof(Z),
        (id & 8) != 0 ? typeof(O) : typeof(Z),
        (id & 4) != 0 ? typeof(O) : typeof(Z),
        (id & 2) != 0 ? typeof(O) : typeof(Z),
        (id & 1) != 0 ? typeof(O) : typeof(Z));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool Matches(AbstractModel model, int hookId)
    {
        var t = model.GetType();
        var map = _typeMasks ??= new Dictionary<Type, (ulong, ulong)>(128);
        if (!map.TryGetValue(t, out var mask))
        {
            mask = ComputeMask(t);
            map[t] = mask;
        }
        return hookId < 64 ? (mask.lo & (1UL << hookId)) != 0 : (mask.hi & (1UL << (hookId - 64))) != 0;
    }

    static (ulong lo, ulong hi) ComputeMask(Type t)
    {
        // Build set of AbstractModel base virtual methods overridden anywhere on t (including intermediate base classes)
        var overridden = new HashSet<MethodInfo>();
        foreach (var m in t.GetMethods(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance))
        {
            if (!m.IsVirtual || m.DeclaringType == typeof(AbstractModel) || m.DeclaringType == typeof(object)) continue;
            var bd = m.GetBaseDefinition();
            if (bd.DeclaringType == typeof(AbstractModel)) overridden.Add(bd);
        }
        ulong lo = 0, hi = 0;
        for (int i = 0; i < _hookCount; i++)
        {
            var vs = _hookVirtuals[i];
            for (int j = 0; j < vs.Length; j++)
            {
                if (overridden.Contains(vs[j]))
                {
                    if (i < 64) lo |= 1UL << i; else hi |= 1UL << (i - 64);
                    break;
                }
            }
        }
        return (lo, hi);
    }

    internal static void Install(Harmony h, MethodInfo combatIter, MethodInfo runIter)
    {
        bool diag = Environment.GetEnvironmentVariable("STS2_HOOK_DIAG") == "1";
        var hookType = typeof(MegaCrit.Sts2.Core.Hooks.Hook);
        var absType = typeof(AbstractModel);
        var baseVirtuals = new HashSet<MethodInfo>(
            absType.GetMethods(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.DeclaredOnly)
                .Where(m => m.IsVirtual && !m.IsFinal && !m.IsAbstract && !m.IsSpecialName));

        var virtsList = new List<MethodInfo[]>();
        var unfilteredPre = new HarmonyMethod(typeof(UnfilteredGate).GetMethod(nameof(UnfilteredGate.Pre))!);
        var unfilteredFinal = new HarmonyMethod(typeof(UnfilteredGate).GetMethod(nameof(UnfilteredGate.Final))!);

        var methods = hookType.GetMethods(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static | BindingFlags.DeclaredOnly);
        int patchedFilter = 0, patchedUnfiltered = 0;
        foreach (var hm in methods)
        {
            if (hm.IsAbstract || hm.ContainsGenericParameters || hm.IsSpecialName) continue;
            var asmAttr = hm.GetCustomAttribute<AsyncStateMachineAttribute>();
            bool isAsync = asmAttr != null;
            if (isAsync) continue; // Only patch synchronous read-only hooks (used during Observation.Frozen); leave async step hooks untouched
            MethodBase? body = hm;

            var foundVirts = new HashSet<MethodInfo>();
            bool callsIter = false, unsafeCast = false;
            var visited = new HashSet<MethodBase>();
            void Scan(MethodBase mb, int depth)
            {
                if (depth > 3 || !visited.Add(mb)) return;
                List<CodeInstruction> insns;
                try { insns = PatchProcessor.GetCurrentInstructions(mb); }
                catch { unsafeCast = true; return; }
                foreach (var ci in insns)
                {
                    if ((ci.opcode == System.Reflection.Emit.OpCodes.Isinst || ci.opcode == System.Reflection.Emit.OpCodes.Castclass)
                        && ci.operand is Type ct && absType.IsAssignableFrom(ct) && ct != absType)
                    {
                        unsafeCast = true;
                    }
                    else if (ci.operand is MethodInfo mi)
                    {
                        if (mi == combatIter || mi == runIter || mi.Name is "IterateHookListeners" or "IterateCombatHookListeners")
                            callsIter = true;
                        else if (mi.DeclaringType == absType && baseVirtuals.Contains(mi.GetBaseDefinition()))
                            foundVirts.Add(mi.GetBaseDefinition());
                        else if (mi.DeclaringType == hookType && mi.IsStatic && !mi.ContainsGenericParameters)
                        {
                            var subAsm = mi.GetCustomAttribute<AsyncStateMachineAttribute>();
                            MethodBase? subBody = subAsm != null
                                ? subAsm.StateMachineType.GetMethod("MoveNext", BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Instance)
                                : mi;
                            if (subBody != null) Scan(subBody, depth + 1);
                        }
                    }
                }
            }
            Scan(body, 0);

            if (!callsIter) continue;
            if (!unsafeCast && foundVirts.Count > 0 && virtsList.Count < MaxHooks)
            {
                int id = virtsList.Count;
                var arr = foundVirts.ToArray();
                virtsList.Add(arr);
                var gt = GateType(id);
                h.Patch(hm, prefix: new HarmonyMethod(gt.GetMethod("Pre")!), finalizer: new HarmonyMethod(gt.GetMethod("Final")!));
                patchedFilter++;
                if (diag) Console.Error.WriteLine($"[hook-filter] #{id,2} sync  Hook.{hm.Name} -> {string.Join(", ", arr.Select(v => v.Name))}");
            }
            else
            {
                h.Patch(hm, prefix: unfilteredPre, finalizer: unfilteredFinal);
                patchedUnfiltered++;
                if (diag) Console.Error.WriteLine($"[hook-filter] UNFILT sync  Hook.{hm.Name} (unsafe={unsafeCast}, virts={foundVirts.Count})");
            }
        }
        _hookVirtuals = virtsList.ToArray();
        _hookCount = _hookVirtuals.Length;
        if (diag) Console.Error.WriteLine($"[hook-filter] Total: {patchedFilter} filtered, {patchedUnfiltered} unfiltered");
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

/// <summary>
/// Clean-room per-Type cache for ModelDb.GetId(Type): maps a runtime model Type directly to its ModelId,
/// avoiding repeated category/entry derivation and string concatenation during step and encode.
/// </summary>
public static class ModelIdCache
{
    [ThreadStatic] static Dictionary<Type, ModelId>? _cache;
    public static bool Enabled = true;

    internal static void Install(Harmony h)
    {
        var m = GameCompat.Method(typeof(ModelDb), nameof(ModelDb.GetId), "模型类型到 ModelId 的缓存（提速）", new[] { typeof(Type) });
        if (m == null) return;
        GameCompat.Patch(h, m, "ModelDb.GetId(Type)",
            prefix: GameCompat.Own(typeof(ModelIdCache), nameof(Pre)),
            postfix: GameCompat.Own(typeof(ModelIdCache), nameof(Post)));
    }

    static bool Pre(Type type, ref ModelId __result, out bool __state)
    {
        __state = false;
        if (!Enabled || type == null) return true;
        if ((_cache ??= new Dictionary<Type, ModelId>(256)).TryGetValue(type, out var id)) { __result = id; __state = true; return false; }
        return true;
    }

    static void Post(Type type, ModelId __result, bool __state)
    {
        if (__state || !Enabled || type == null || __result == null) return;
        var c = _cache ??= new Dictionary<Type, ModelId>(256);
        if (c.Count < 4096) c[type] = __result;
    }
}
