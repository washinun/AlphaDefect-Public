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
        public int AlliesVer = -1, EnemiesVer = -1;
        public IReadOnlyList<Creature>? Creatures, PlayerCreatures;
        public IReadOnlyList<Player>? Players;
    }

    static readonly ConditionalWeakTable<CombatState, Cache> Caches = new();
    [ThreadStatic] static CombatState? _lastCs;
    [ThreadStatic] static Cache? _lastCache;
    static readonly AccessTools.FieldRef<CombatState, List<Creature>> AlliesRef = AccessTools.FieldRefAccess<CombatState, List<Creature>>("_allies");
    static readonly AccessTools.FieldRef<CombatState, List<Creature>> EnemiesRef = AccessTools.FieldRefAccess<CombatState, List<Creature>>("_enemies");

    /// <summary>
    /// Clear all thread-static caches after in-place HeapSnapshot.Restore(), Branch.Apply(), or session boundaries.
    /// ClonePolicy.SkipStatic skips [ThreadStatic] fields while Restore() mutates live game objects in place.
    /// </summary>
    public static void InvalidateThreadCaches()
    {
        _lastCs = null;
        _lastCache = null;
        HookListenerPool.InvalidateThreadCaches();
    }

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
        int av = HookListenerPool.ListVer(allies);
        int ev = HookListenerPool.ListVer(enemies);
        if (c.Creatures == null || c.AlliesVer != av || c.EnemiesVer != ev)
        {
            c.AlliesVer = av;
            c.EnemiesVer = ev;
            var all = new List<Creature>(allies.Count + enemies.Count);
            all.AddRange(allies);
            all.AddRange(enemies);
            var pcs = new List<Creature>(allies.Count);
            var pls = new List<Player>(allies.Count);
            for (int i = 0; i < all.Count; i++)
                if (all[i].IsPlayer) { pcs.Add(all[i]); pls.Add(all[i].Player!); }
            c.Creatures = all;
            c.PlayerCreatures = pcs;
            c.Players = pls;
        }
        return c;
    }

    static bool CreaturesPrefix(CombatState __instance, ref IReadOnlyList<Creature> __result) { __result = Valid(__instance).Creatures!; return false; }
    static bool PlayerCreaturesPrefix(CombatState __instance, ref IReadOnlyList<Creature> __result) { __result = Valid(__instance).PlayerCreatures!; return false; }
    static bool PlayersPrefix(CombatState __instance, ref IReadOnlyList<Player> __result) { __result = Valid(__instance).Players!; return false; }
}

/// <summary>
/// Clean-room listener cache and virtual-override dispatch filter for CombatState.IterateHookListeners and
/// RunState.IterateHookListeners.
/// Does not restate any game method: wraps IterateHookListeners and Hook.* via Harmony Prefix/Postfix/Finalizer.
/// - During Observation.Frozen (encode/decision): caches listener arrays per FrozenEpoch.
/// - During step (non-frozen): only for verified synchronous filtered hooks (ActiveHookSlot > 0), validates
///   an O(1) structural version stamp across combat/run List&lt;T&gt;._version counters and mutation generation,
///   reusing immutable AbstractModel[] filtered arrays across consecutive hook calls. Async/unfiltered hooks
///   (ActiveHookSlot == 0) always fall through to the game's lazy iterator so mid-iteration listener mutations
///   (such as HexPower.AfterDeath clearing Hexed afflictions) never yield detached models.
/// ThreadStatic caches are automatically skipped by ClonePolicy.SkipStatic.
/// </summary>
public static class HookListenerPool
{
    public static bool Enabled = true;
    public static bool FreezeEnabled = true;
    public static bool StepCacheEnabled = true;
    public static bool FilterEnabled = true;
    public static bool Installed { get; private set; }

    const int MaxHooks = 256;

    static class ListStamp<T>
    {
        static readonly AccessTools.FieldRef<List<T>, int> ListVer = AccessTools.FieldRefAccess<List<T>, int>("_version");
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static int Version(List<T> l) => ListVer(l);
        static readonly AccessTools.FieldRef<System.Collections.ObjectModel.ReadOnlyCollection<T>, IList<T>>? RocListRef = MakeRocRef();

        static AccessTools.FieldRef<System.Collections.ObjectModel.ReadOnlyCollection<T>, IList<T>>? MakeRocRef()
        {
            var t = typeof(System.Collections.ObjectModel.ReadOnlyCollection<T>);
            if (t.GetField("list", BindingFlags.NonPublic | BindingFlags.Instance) != null)
                return AccessTools.FieldRefAccess<System.Collections.ObjectModel.ReadOnlyCollection<T>, IList<T>>("list");
            if (t.GetField("_list", BindingFlags.NonPublic | BindingFlags.Instance) != null)
                return AccessTools.FieldRefAccess<System.Collections.ObjectModel.ReadOnlyCollection<T>, IList<T>>("_list");
            return null;
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public static bool TryVersion(IReadOnlyList<T>? xs, out int ver)
        {
            if (xs is List<T> l) { ver = ListVer(l); return true; }
            if (xs is T[] arr)
            {
                int h = arr.Length;
                for (int i = 0; i < arr.Length; i++) h = unchecked(h * 31 + RuntimeHelpers.GetHashCode(arr[i]));
                ver = h;
                return true;
            }
            if (xs is System.Collections.ObjectModel.ReadOnlyCollection<T> r && RocListRef != null)
            {
                var inner = RocListRef(r);
                if (inner is List<T> rl) { ver = ListVer(rl); return true; }
                if (inner is T[] rarr)
                {
                    int h = rarr.Length;
                    for (int i = 0; i < rarr.Length; i++) h = unchecked(h * 31 + RuntimeHelpers.GetHashCode(rarr[i]));
                    ver = h;
                    return true;
                }
            }
            ver = 0;
            return false;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static int ListVer(List<Creature> l) => ListStamp<Creature>.Version(l);

    static readonly AccessTools.FieldRef<CombatState, List<Creature>> AlliesRef = AccessTools.FieldRefAccess<CombatState, List<Creature>>("_allies");
    static readonly AccessTools.FieldRef<CombatState, List<Creature>> EnemiesRef = AccessTools.FieldRefAccess<CombatState, List<Creature>>("_enemies");

    // Global counter bumped on rare in-place model mutations that don't change List._version (card enchantment/affliction, etc.)
    [ThreadStatic] internal static int StepMutationGen;
    internal static void BumpStepMutation() => StepMutationGen++;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    static ulong Mix(ulong h, ulong v) => unchecked((h ^ v) * 0x100000001B3UL);

    static bool TryCombatStamp(CombatState cs, out ulong stamp)
    {
        ulong h = 0xCBF29CE484222325UL;
        h = Mix(h, (uint)StepMutationGen);
        var cm = CombatManager.Instance;
        h = Mix(h, cm.IsInProgress ? 1UL : 0UL);
        var allies = AlliesRef(cs);
        var enemies = EnemiesRef(cs);
        h = Mix(h, (uint)ListStamp<Creature>.Version(allies));
        h = Mix(h, (uint)ListStamp<Creature>.Version(enemies));
        for (int i = 0; i < allies.Count; i++)
        {
            var c = allies[i];
            if (!ListStamp<PowerModel>.TryVersion(c.Powers, out int pv)) { stamp = 0; return false; }
            h = Mix(h, (uint)pv);
            h = Mix(h, (c.IsAlive ? 1UL : 0UL) | (c.IsDead ? 2UL : 0UL) | (c.CurrentHp <= 0 ? 4UL : 0UL) | (c.IsPlayer ? 8UL : 0UL));
            if (c.Player is { } p)
            {
                if (!MixPlayer(p, ref h)) { stamp = 0; return false; }
            }
        }
        for (int i = 0; i < enemies.Count; i++)
        {
            var c = enemies[i];
            if (!ListStamp<PowerModel>.TryVersion(c.Powers, out int pv)) { stamp = 0; return false; }
            h = Mix(h, (uint)pv);
            h = Mix(h, (c.IsAlive ? 1UL : 0UL) | (c.IsDead ? 2UL : 0UL) | (c.CurrentHp <= 0 ? 4UL : 0UL));
        }
        if (cs.Modifiers is { Count: > 0 } cmods)
        {
            if (!ListStamp<ModifierModel>.TryVersion(cmods, out int mv)) { stamp = 0; return false; }
            h = Mix(h, (uint)mv);
        }
        stamp = h;
        return true;
    }

    static bool MixPlayer(Player p, ref ulong h)
    {
        h = Mix(h, p.IsActiveForHooks ? 1UL : 0UL);
        if (!ListStamp<RelicModel>.TryVersion(p.Relics, out int rv)) return false;
        h = Mix(h, (uint)rv);
        var pots = p.PotionSlots;
        if (ListStamp<PotionModel?>.TryVersion(pots, out int ptv)) h = Mix(h, (uint)ptv);
        else
        {
            h = Mix(h, (uint)pots.Count);
            for (int i = 0; i < pots.Count; i++) h = Mix(h, (uint)RuntimeHelpers.GetHashCode(pots[i]));
        }
        h = Mix(h, (uint)RuntimeHelpers.GetHashCode(p.PlayerCombatState));
        if (p.PlayerCombatState is { } pcs)
        {
            var piles = pcs.AllPiles;
            for (int i = 0; i < piles.Count; i++)
            {
                if (!ListStamp<CardModel>.TryVersion(piles[i].Cards, out int cv)) return false;
                h = Mix(h, (uint)cv);
            }
            if (!ListStamp<OrbModel>.TryVersion(pcs.OrbQueue.Orbs, out int ov)) return false;
            h = Mix(h, (uint)ov);
        }
        return true;
    }

    static bool TryRunStamp(RunState rs, CombatState? cs, out ulong stamp)
    {
        ulong h = 0x84222325CBF29CE4UL;
        h = Mix(h, (uint)StepMutationGen);
        h = Mix(h, (uint)RuntimeHelpers.GetHashCode(rs.CurrentRoom));
        h = Mix(h, (uint)RuntimeHelpers.GetHashCode(rs.Act));
        if (rs.Modifiers is { Count: > 0 } rmods)
        {
            if (!ListStamp<ModifierModel>.TryVersion(rmods, out int mv)) { stamp = 0; return false; }
            h = Mix(h, (uint)mv);
        }
        if (cs != null)
        {
            if (!TryCombatStamp(cs, out ulong csStamp)) { stamp = 0; return false; }
            h = Mix(h, csStamp);
        }
        else
        {
            var players = rs.Players;
            h = Mix(h, (uint)players.Count);
            for (int i = 0; i < players.Count; i++)
            {
                var p = players[i];
                if (!MixPlayer(p, ref h)) { stamp = 0; return false; }
                if (!ListStamp<CardModel>.TryVersion(p.Deck.Cards, out int dv)) { stamp = 0; return false; }
                h = Mix(h, (uint)dv);
            }
        }
        stamp = h;
        return true;
    }

    sealed class ListenerSlot
    {
        public int FrozenEpoch = -1;
        public ulong StepStamp;
        public bool HasStepStamp;
        public int CacheEpoch;
        public object? Instance;
        public object? Arg;
        public AbstractModel[] Items = Array.Empty<AbstractModel>();
        public readonly AbstractModel[][] Filtered = new AbstractModel[MaxHooks][];
        public readonly int[] FilteredEpoch = new int[MaxHooks];
        public readonly List<AbstractModel> Scratch = new(128);
        public bool Building;

        public ListenerSlot() { Array.Fill(FilteredEpoch, -1); }

        [ThreadStatic] static AbstractModel[]? _filterScratch;
        internal static void ClearScratch() => _filterScratch = null;

        public AbstractModel[] GetFiltered(int hookId)
        {
            int ep = CacheEpoch;
            if (FilteredEpoch[hookId] == ep) return Filtered[hookId];
            var src = Items;
            int n = src.Length;
            var buf = _filterScratch;
            if (buf == null || buf.Length < n) _filterScratch = buf = new AbstractModel[Math.Max(256, n)];
            int count = 0;
            for (int i = 0; i < n; i++)
            {
                var item = src[i];
                if (HookDispatchFilter.Matches(item, hookId)) buf[count++] = item;
            }
            AbstractModel[] arr;
            if (count == 0) arr = Array.Empty<AbstractModel>();
            else
            {
                arr = new AbstractModel[count];
                Array.Copy(buf, arr, count);
            }
            Filtered[hookId] = arr;
            FilteredEpoch[hookId] = ep;
            return arr;
        }
    }

    [ThreadStatic] static ListenerSlot? _combat;
    [ThreadStatic] static ListenerSlot? _run;
    static MethodInfo? _combatIterOrig;
    static MethodInfo? _runIterOrig;

    internal static void InvalidateThreadCaches()
    {
        _combat = null;
        _run = null;
        ListenerSlot.ClearScratch();
        StepMutationGen++;
        HookDispatchFilter.ActiveHookSlot = 0;
    }

    internal static void Install(Harmony h)
    {
        var cm = GameCompat.Method(typeof(CombatState), "IterateHookListeners", "战斗钩子监听者缓存（提速）", Type.EmptyTypes);
        var rm = GameCompat.Method(typeof(RunState), "IterateHookListeners", "整局钩子监听者缓存（提速）", new[] { typeof(CombatState) })
            ?? GameCompat.Method(typeof(RunState), "IterateHookListeners", "整局钩子监听者缓存（提速）", new[] { typeof(ICombatState) });
        if (cm == null || rm == null) return;
        _combatIterOrig = cm;
        _runIterOrig = rm;
        GameCompat.Patch(h, cm, "CombatState.IterateHookListeners",
            prefix: GameCompat.Own(typeof(HookListenerPool), nameof(CombatPre)),
            postfix: GameCompat.Own(typeof(HookListenerPool), nameof(CombatPost)));
        GameCompat.Patch(h, rm, "RunState.IterateHookListeners",
            prefix: GameCompat.Own(typeof(HookListenerPool), nameof(RunPre)),
            postfix: GameCompat.Own(typeof(HookListenerPool), nameof(RunPost)));
        if (Environment.GetEnvironmentVariable("STS2_NO_STEP_CACHE") != null) StepCacheEnabled = false;
        if (StepCacheEnabled) InstallMutationBumps(h);
        if (Environment.GetEnvironmentVariable("STS2_NO_HOOK_FILTER") == null)
            HookDispatchFilter.Install(h, cm, rm);
        Installed = true;
    }

    static void InstallMutationBumps(Harmony h)
    {
        var bump = new HarmonyMethod(typeof(HookListenerPool).GetMethod(nameof(BumpStepMutation), BindingFlags.NonPublic | BindingFlags.Static)!);
        void PatchAll(Type t, params string[] names)
        {
            foreach (var n in names)
                foreach (var m in t.GetMethods(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.DeclaredOnly))
                    if (m.Name == n && !m.IsAbstract && !m.ContainsGenericParameters)
                        h.Patch(m, postfix: bump);
        }
        // In-place card enchantment/affliction and relic state mutations that don't change List._version
        PatchAll(typeof(CardModel), "EnchantInternal", "ClearEnchantmentInternal", "AfflictInternal", "ClearAfflictionInternal");
        PatchAll(typeof(RelicModel), "set_Status", "set_IsMelted", "Melt");
    }

    struct CallState
    {
        public bool BuildFrozen;
        public bool BuildStep;
        public ulong Stamp;
    }

    static bool CombatPre(CombatState __instance, ref IEnumerable<AbstractModel> __result, out CallState __state)
    {
        __state = default;
        if (!Enabled) return true;
        var slot = _combat ??= new ListenerSlot();
        if (slot.Building) return true;
        int hookId = FilterEnabled ? HookDispatchFilter.ActiveHookSlot - 1 : -1;
        if (FreezeEnabled && Observation.Frozen)
        {
            int ep = Observation.FrozenEpoch;
            if (slot.FrozenEpoch == ep && ReferenceEquals(slot.Instance, __instance))
            {
                __result = hookId >= 0 ? slot.GetFiltered(hookId) : slot.Items;
                return false;
            }
            __state.BuildFrozen = true;
            return true;
        }
        // Never materialize an eager AbstractModel[] snapshot for async/unfiltered hooks (ActiveHookSlot == 0):
        // those hooks can mutate listeners mid-iteration (e.g. HexPower.AfterDeath detaching Hexed afflictions),
        // which causes a pre-snapshotted array to yield detached models and crash HookPlayerChoiceContext.GetOwner.
        if (StepCacheEnabled && HookDispatchFilter.ActiveHookSlot > 0 && TryCombatStamp(__instance, out ulong stamp))
        {
            if (slot.HasStepStamp && slot.StepStamp == stamp && ReferenceEquals(slot.Instance, __instance))
            {
                __result = hookId >= 0 ? slot.GetFiltered(hookId) : slot.Items;
                return false;
            }
            __state.BuildStep = true;
            __state.Stamp = stamp;
            return true;
        }
        return true;
    }

    static void CombatPost(CombatState __instance, ref IEnumerable<AbstractModel> __result, CallState __state)
    {
        if (__result == null || !Enabled) return;
        if (!__state.BuildFrozen && !__state.BuildStep) return;
        var slot = _combat ??= new ListenerSlot();
        if (slot.Building) return;
        slot.Building = true;
        try
        {
            slot.FrozenEpoch = -1;
            slot.HasStepStamp = false;
            slot.Scratch.Clear();
            int savedSlot = HookDispatchFilter.ActiveHookSlot;
            HookDispatchFilter.ActiveHookSlot = 0;
            try { foreach (var item in __result) slot.Scratch.Add(item); }
            finally { HookDispatchFilter.ActiveHookSlot = savedSlot; }
            slot.Items = slot.Scratch.Count == 0 ? Array.Empty<AbstractModel>() : slot.Scratch.ToArray();
            slot.Instance = __instance;
            slot.CacheEpoch++;
            if (__state.BuildFrozen && Observation.Frozen) slot.FrozenEpoch = Observation.FrozenEpoch;
            else if (__state.BuildStep) { slot.StepStamp = __state.Stamp; slot.HasStepStamp = true; }
            int hookId = FilterEnabled ? HookDispatchFilter.ActiveHookSlot - 1 : -1;
            __result = hookId >= 0 ? slot.GetFiltered(hookId) : slot.Items;
        }
        finally { slot.Building = false; }
    }

    static bool RunPre(RunState __instance, object? __0, ref IEnumerable<AbstractModel> __result, out CallState __state)
    {
        __state = default;
        if (!Enabled) return true;
        var slot = _run ??= new ListenerSlot();
        if (slot.Building) return true;
        int hookId = FilterEnabled ? HookDispatchFilter.ActiveHookSlot - 1 : -1;
        if (FreezeEnabled && Observation.Frozen)
        {
            int ep = Observation.FrozenEpoch;
            if (slot.FrozenEpoch == ep && ReferenceEquals(slot.Instance, __instance) && ReferenceEquals(slot.Arg, __0))
            {
                __result = hookId >= 0 ? slot.GetFiltered(hookId) : slot.Items;
                return false;
            }
            __state.BuildFrozen = true;
            return true;
        }
        // Never materialize an eager AbstractModel[] snapshot for async/unfiltered hooks (ActiveHookSlot == 0).
        if (StepCacheEnabled && HookDispatchFilter.ActiveHookSlot > 0 && (__0 == null || __0 is CombatState) && TryRunStamp(__instance, __0 as CombatState, out ulong stamp))
        {
            if (slot.HasStepStamp && slot.StepStamp == stamp && ReferenceEquals(slot.Instance, __instance) && ReferenceEquals(slot.Arg, __0))
            {
                __result = hookId >= 0 ? slot.GetFiltered(hookId) : slot.Items;
                return false;
            }
            __state.BuildStep = true;
            __state.Stamp = stamp;
            return true;
        }
        return true;
    }

    static void RunPost(RunState __instance, object? __0, ref IEnumerable<AbstractModel> __result, CallState __state)
    {
        if (__result == null || !Enabled) return;
        if (!__state.BuildFrozen && !__state.BuildStep) return;
        var slot = _run ??= new ListenerSlot();
        if (slot.Building) return;
        slot.Building = true;
        try
        {
            slot.FrozenEpoch = -1;
            slot.HasStepStamp = false;
            slot.Scratch.Clear();
            int savedSlot = HookDispatchFilter.ActiveHookSlot;
            HookDispatchFilter.ActiveHookSlot = 0;
            try { foreach (var item in __result) slot.Scratch.Add(item); }
            finally { HookDispatchFilter.ActiveHookSlot = savedSlot; }
            slot.Items = slot.Scratch.Count == 0 ? Array.Empty<AbstractModel>() : slot.Scratch.ToArray();
            slot.Instance = __instance;
            slot.Arg = __0;
            slot.CacheEpoch++;
            if (__state.BuildFrozen && Observation.Frozen) slot.FrozenEpoch = Observation.FrozenEpoch;
            else if (__state.BuildStep) { slot.StepStamp = __state.Stamp; slot.HasStepStamp = true; }
            int hookId = FilterEnabled ? HookDispatchFilter.ActiveHookSlot - 1 : -1;
            __result = hookId >= 0 ? slot.GetFiltered(hookId) : slot.Items;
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
    const int MaxHooks = 256;

    readonly struct Mask256
    {
        public readonly ulong M0, M1, M2, M3;
        public Mask256(ulong m0, ulong m1, ulong m2, ulong m3) { M0 = m0; M1 = m1; M2 = m2; M3 = m3; }
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public bool Has(int id) => (id >> 6) switch
        {
            0 => (M0 & (1UL << id)) != 0,
            1 => (M1 & (1UL << (id - 64))) != 0,
            2 => (M2 & (1UL << (id - 128))) != 0,
            _ => (M3 & (1UL << (id - 192))) != 0,
        };
    }

    [ThreadStatic] internal static int ActiveHookSlot; // 0 = unfiltered, 1..MaxHooks = hookId + 1
    [ThreadStatic] static Dictionary<Type, Mask256>? _typeMasks;

    static MethodInfo[][] _hookVirtuals = Array.Empty<MethodInfo[]>();
    static int _hookCount;

    struct Z { }
    struct O { }

    static class Gate<B7, B6, B5, B4, B3, B2, B1, B0>
    {
        static readonly int Slot = 1 + (
            (typeof(B7) == typeof(O) ? 128 : 0) | (typeof(B6) == typeof(O) ? 64 : 0) |
            (typeof(B5) == typeof(O) ? 32 : 0) | (typeof(B4) == typeof(O) ? 16 : 0) |
            (typeof(B3) == typeof(O) ? 8 : 0) | (typeof(B2) == typeof(O) ? 4 : 0) |
            (typeof(B1) == typeof(O) ? 2 : 0) | (typeof(B0) == typeof(O) ? 1 : 0));

        public static void Pre(out int __state)
        {
            __state = ActiveHookSlot;
            ActiveHookSlot = Slot;
        }

        public static Exception? Final(Exception? __exception, int __state)
        {
            ActiveHookSlot = __state;
            return __exception;
        }
    }

    static class UnfilteredGate
    {
        public static void Pre(out int __state)
        {
            __state = ActiveHookSlot;
            ActiveHookSlot = 0;
        }

        public static Exception? Final(Exception? __exception, int __state)
        {
            ActiveHookSlot = __state;
            return __exception;
        }
    }

    static Type GateType(int id) => typeof(Gate<,,,,,,,>).MakeGenericType(
        (id & 128) != 0 ? typeof(O) : typeof(Z),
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
        var map = _typeMasks ??= new Dictionary<Type, Mask256>(128);
        if (!map.TryGetValue(t, out var mask))
        {
            mask = ComputeMask(t);
            map[t] = mask;
        }
        return mask.Has(hookId);
    }

    static Mask256 ComputeMask(Type t)
    {
        var overridden = new HashSet<MethodInfo>();
        foreach (var m in t.GetMethods(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance))
        {
            if (!m.IsVirtual || m.DeclaringType == typeof(AbstractModel) || m.DeclaringType == typeof(object)) continue;
            var bd = m.GetBaseDefinition();
            if (bd.DeclaringType == typeof(AbstractModel)) overridden.Add(bd);
        }
        ulong m0 = 0, m1 = 0, m2 = 0, m3 = 0;
        for (int i = 0; i < _hookCount; i++)
        {
            var vs = _hookVirtuals[i];
            for (int j = 0; j < vs.Length; j++)
            {
                if (overridden.Contains(vs[j]))
                {
                    switch (i >> 6)
                    {
                        case 0: m0 |= 1UL << i; break;
                        case 1: m1 |= 1UL << (i - 64); break;
                        case 2: m2 |= 1UL << (i - 128); break;
                        default: m3 |= 1UL << (i - 192); break;
                    }
                    break;
                }
            }
        }
        return new Mask256(m0, m1, m2, m3);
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
            MethodBase? body = isAsync
                ? asmAttr!.StateMachineType.GetMethod("MoveNext", BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Instance)
                : hm;
            if (body == null) continue;

            var foundVirts = new HashSet<MethodInfo>();
            bool callsIter = false, unsafeCast = false;
            var visited = new HashSet<MethodBase>();
            void Scan(MethodBase mb, int depth)
            {
                if (depth > 3) { unsafeCast = true; return; }
                if (!visited.Add(mb)) return;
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
                        else if (mi.DeclaringType == hookType && mi.IsStatic)
                        {
                            if (mi.ContainsGenericParameters) { unsafeCast = true; continue; }
                            var subAsm = mi.GetCustomAttribute<AsyncStateMachineAttribute>();
                            if (subAsm != null) { unsafeCast = true; continue; }
                            Scan(mi, depth + 1);
                        }
                        else if (mi.DeclaringType != absType && mi.DeclaringType != hookType
                            && mi.DeclaringType?.Assembly == hookType.Assembly)
                        {
                            foreach (var p in mi.GetParameters())
                            {
                                var pt = p.ParameterType;
                                if (pt == absType || pt == typeof(IEnumerable<AbstractModel>))
                                {
                                    unsafeCast = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            Scan(body, 0);

            if (!callsIter) continue;
            // Method-level Prefix/Finalizer only brackets up to the first yielding await on async methods;
            // never apply a filtered gate to async Hook.* methods so continuations cannot run under a wrong mask.
            if (!isAsync && !unsafeCast && foundVirts.Count > 0 && virtsList.Count < MaxHooks)
            {
                int id = virtsList.Count;
                var arr = foundVirts.ToArray();
                virtsList.Add(arr);
                var gt = GateType(id);
                h.Patch(hm, prefix: new HarmonyMethod(gt.GetMethod("Pre")!), finalizer: new HarmonyMethod(gt.GetMethod("Final")!));
                patchedFilter++;
                if (diag) Console.Error.WriteLine($"[hook-filter] #{id,3} sync  Hook.{hm.Name} -> {string.Join(", ", arr.Select(v => v.Name))}");
            }
            else
            {
                h.Patch(hm, prefix: unfilteredPre, finalizer: unfilteredFinal);
                patchedUnfiltered++;
                if (diag) Console.Error.WriteLine($"[hook-filter] UNFILT {(isAsync ? "async" : "sync ")} Hook.{hm.Name} (unsafe={unsafeCast}, virts={foundVirts.Count})");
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
