using System.Globalization;
using System.Text;

namespace Bubble.Core;

public sealed class GrayImage
{
    private readonly byte[] pixels;
    public const int MaxPixels = 24_000_000;

    public GrayImage(int width, int height, byte[] pixels)
    {
        ArgumentNullException.ThrowIfNull(pixels);
        if (width <= 0 || height <= 0 || (long)width * height > MaxPixels ||
            pixels.Length != (long)width * height)
            throw new ArgumentException("Invalid or oversized gray image.");
        Width = width;
        Height = height;
        this.pixels = (byte[])pixels.Clone();
    }

    public int Width { get; }
    public int Height { get; }
    public byte this[int x, int y] => pixels[y * Width + x];
    public byte[] CopyPixels() => (byte[])pixels.Clone();
    internal ReadOnlySpan<byte> Row(int y) => pixels.AsSpan(y * Width, Width);
}

public enum AnswerStatus { Blank, Valid, Multiple, Uncertain }

public sealed record SheetAnswer(int Question, AnswerStatus Status, char? Choice, double[] Fill);

public sealed record ScanResult(string? Rejection, IReadOnlyList<SheetAnswer> Answers)
{
    public bool Accepted => Rejection is null;
}

public static class DemoLayout
{
    public const string TemplateId = "BSS-DEMO-10-V1";
    public const int Width = 850;
    public const int Height = 1100;
    public const int Questions = 10;
    public const string Choices = "ABCD";
    public const string FixtureKey = "ABCDABCDAB";
    internal const int MarkerHalf = 12;
    internal const int Radius = 19;
    internal static readonly (int X, int Y)[] Anchors = [(66, 66), (784, 66), (66, 1034), (784, 1034)];
    internal static readonly int[] Signature = [1, 1, 0, 0, 1, 0, 1];

    public static (int X, int Y) Bubble(int question, int choice)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(question, 1);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(question, Questions);
        ArgumentOutOfRangeException.ThrowIfNegative(choice);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(choice, Choices.Length);
        return (350 + choice * 120, 304 + (question - 1) * 67);
    }
}

// No sheet can produce an official grade. A provisional count is available only when
// every row is unambiguous and a key was supplied.
public static class Report
{
    public static bool TryParseKey(string? value, out string? key)
    {
        key = string.IsNullOrWhiteSpace(value)
            ? null
            : new string(value.Where(c => !char.IsWhiteSpace(c)).ToArray()).ToUpperInvariant();
        return key is null ||
            (key.Length == DemoLayout.Questions && key.All(c => DemoLayout.Choices.Contains(c)));
    }

    public static int? ProvisionalScore(ScanResult scan, string? key)
    {
        if (!scan.Accepted || !TryParseKey(key, out key) || key is null ||
            scan.Answers.Count != DemoLayout.Questions || scan.Answers.Any(a => a.Status != AnswerStatus.Valid))
            return null;
        var answerKey = key;
        return scan.Answers.Count(a => a.Choice == answerKey[a.Question - 1]);
    }

    public static string Csv(ScanResult scan, string? key)
    {
        if (!scan.Accepted) throw new InvalidOperationException("Rejected sheets cannot be exported.");
        if (!TryParseKey(key, out key)) throw new ArgumentException("Invalid demo answer key.");
        var csv = new StringBuilder("template,question,status,answer,key,match,A_fill,B_fill,C_fill,D_fill\r\n");
        foreach (var row in scan.Answers)
        {
            var expected = key?[row.Question - 1];
            var match = row.Status != AnswerStatus.Valid || expected is null
                ? "review"
                : (row.Choice == expected ? "yes" : "no");
            csv.Append(DemoLayout.TemplateId).Append(',').Append(row.Question)
                .Append(',').Append(row.Status).Append(',').Append(row.Choice)
                .Append(',').Append(expected).Append(',').Append(match);
            foreach (var fill in row.Fill)
                csv.Append(',').Append(fill.ToString("0.000", CultureInfo.InvariantCulture));
            csv.Append("\r\n");
        }
        return csv.ToString();
    }
}
