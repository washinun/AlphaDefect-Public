using MegaCrit.Sts2.Core.Models;

namespace Sts2Headless;

// Draw-pile ties in public content order (reset flag "canonical_draw": true; off by default).
//
// The unknown part of the draw pile is written sorted by (Vocab.Model, CurrentUpgradeLevel) with a stable sort, so copies that
// share both keep their hidden pile order. When such copies differ in anything else (an enchantment, a card modifier sub-token,
// a cost or other feature), the frame's token order shows their relative hidden position, and a reseed (RunSession.Reseed,
// Branch.Apply) that shuffles the pile can change the public frame (test C, REPORT.md "Test C: the public frame after a reseed").
//
// With the flag on, each run of tied cards is reordered after it is written by its public content only:
//   1. the card token's ints (kind, vocab ID, zone, owner, enchantment ID), then its features, in column order;
//   2. then its sub-tokens (affliction, disabled enchantment, CARDMOD:*, TINKER:*) in the order AddCard writes them: each one's ints
//      except the owner (that is the card's own index), then its features; a card with fewer sub-tokens sorts first when the rest
//      is equal.
// Features compare by value, then by their bits (so 0 and -0 are not left tied). Cards whose public content is identical keep
// their pile order; swapping them changes only the privileged block, which carries the pile position by design.
// The privileged features (tok_priv) are never read for the order. Each card's rows move with it, its sub-tokens' owner index is
// rewritten to the card's new index, and _index (candidate and other references) points to the new index.
public sealed partial class Observation
{
    /// <summary>Reset flag "canonical_draw": order draw-pile ties on their public token content (see the file header).</summary>
    public static bool CanonicalDraw;

    /// <summary>Reorders each run of tied cards in the unknown draw pile. <paramref name="starts"/> holds each written card and the
    /// index of its card token, in written order; the last card's rows end at NumTokens.</summary>
    void SortDrawTies(List<(CardModel card, int start)> starts)
    {
        int n = starts.Count;
        if (n < 2) return;
        int end = NumTokens;
        int fw = TF.Count / end, pw = TP.Count / end;
        int i = 0;
        while (i < n)
        {
            var c0 = starts[i].card;
            string m0 = Vocab.Model(c0);
            int u0 = c0.CurrentUpgradeLevel;
            int j = i + 1;
            while (j < n && starts[j].card.CurrentUpgradeLevel == u0 && string.Equals(Vocab.Model(starts[j].card), m0, StringComparison.Ordinal)) j++;
            if (j - i > 1) SortRun(starts, i, j, end, fw, pw);
            i = j;
        }
    }

    void SortRun(List<(CardModel card, int start)> starts, int from, int to, int end, int fw, int pw)
    {
        int count = to - from;
        int first = starts[from].start, last = to < starts.Count ? starts[to].start : end;
        int Start(int k) => starts[from + k].start;
        int Stop(int k) => from + k + 1 < starts.Count ? starts[from + k + 1].start : end;
        var order = new int[count];
        for (int k = 0; k < count; k++) order[k] = k;
        int Compare(int a, int b)
        {
            int sa = Start(a), sb = Start(b), na = Stop(a) - sa, nb = Stop(b) - sb;
            int rows = Math.Min(na, nb);
            for (int r = 0; r < rows; r++)
            {
                int ra = sa + r, rb = sb + r;
                for (int col = 0; col < TokInts; col++)
                {
                    if (r > 0 && col == 3) continue;        // a sub-token's owner is its card's own index
                    int x = TI[ra * TokInts + col].CompareTo(TI[rb * TokInts + col]);
                    if (x != 0) return x;
                }
                for (int col = 0; col < fw; col++)
                {
                    float fa = TF[ra * fw + col], fb = TF[rb * fw + col];
                    int x = fa.CompareTo(fb);
                    if (x == 0) x = BitConverter.SingleToInt32Bits(fa).CompareTo(BitConverter.SingleToInt32Bits(fb));
                    if (x != 0) return x;
                }
            }
            if (na != nb) return na.CompareTo(nb);
            return a.CompareTo(b);      // identical public content: keep the pile order
        }
        Array.Sort(order, Compare);
        bool moved = false;
        for (int k = 0; k < count; k++) if (order[k] != k) { moved = true; break; }
        if (!moved) return;
        int span = last - first;
        var ti = new int[span * TokInts];
        var tf = new float[span * fw];
        var tp = new float[span * pw];
        for (int q = 0; q < ti.Length; q++) ti[q] = TI[first * TokInts + q];
        for (int q = 0; q < tf.Length; q++) tf[q] = TF[first * fw + q];
        for (int q = 0; q < tp.Length; q++) tp[q] = TP[first * pw + q];
        int dst = first;
        var placed = new (CardModel card, int start)[count];
        for (int k = 0; k < count; k++)
        {
            int src = Start(order[k]), rows = Stop(order[k]) - src, rel = src - first;
            for (int r = 0; r < rows; r++)
            {
                for (int col = 0; col < TokInts; col++) TI[(dst + r) * TokInts + col] = ti[(rel + r) * TokInts + col];
                if (r > 0 && ti[(rel + r) * TokInts + 3] == src) TI[(dst + r) * TokInts + 3] = dst;     // sub-token owner: the card's new index
                for (int col = 0; col < fw; col++) TF[(dst + r) * fw + col] = tf[(rel + r) * fw + col];
                for (int col = 0; col < pw; col++) TP[(dst + r) * pw + col] = tp[(rel + r) * pw + col];
            }
            var card = starts[from + order[k]].card;
            _index[card] = dst;
            placed[k] = (card, dst);
            dst += rows;
        }
        for (int k = 0; k < count; k++) starts[from + k] = placed[k];
    }
}
