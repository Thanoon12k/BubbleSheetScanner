using Bubble.Core;

static void Verify(bool condition, string title)
{
    if (!condition) throw new InvalidOperationException("FAIL: " + title);
    Console.WriteLine("PASS: " + title);
}

static GrayImage Transform(GrayImage source, int width, int height, Func<int, int, (int X, int Y)> map,
    Func<byte, byte>? tone = null)
{
    var data = new byte[width * height];
    for (var y = 0; y < height; y++)
    for (var x = 0; x < width; x++)
    {
        var (xx, yy) = map(x, y);
        var value = xx >= 0 && xx < source.Width && yy >= 0 && yy < source.Height
            ? source[xx, yy] : (byte)255;
        data[y * width + x] = tone?.Invoke(value) ?? value;
    }
    return new GrayImage(width, height, data);
}

var blank = SyntheticForm.Create();
var result = TemplateScanner.Scan(blank);
Verify(result.Accepted && result.Answers.All(x => x.Status == AnswerStatus.Blank),
    "blank template accepted; all ten rows blank");
var example = SyntheticForm.MarkedExample();
result = TemplateScanner.Scan(example);
Verify(result.Accepted && result.Answers.Count == 10 &&
    result.Answers.Select(x => x.Status).SequenceEqual(new[]
    {
        AnswerStatus.Valid, AnswerStatus.Multiple, AnswerStatus.Blank, AnswerStatus.Uncertain,
        AnswerStatus.Uncertain, AnswerStatus.Valid, AnswerStatus.Valid, AnswerStatus.Valid,
        AnswerStatus.Valid, AnswerStatus.Valid,
    }), "expected single, multiple, blank and faint/competing classifications");
Verify(result.Answers[0].Choice == 'A' && result.Answers[1].Choice is null &&
    result.Answers[2].Choice is null && result.Answers[3].Choice is null &&
    result.Answers[4].Choice is null && result.Answers[9].Choice == 'B',
    "uncertain, blank and multiple rows give no guessed option");
Verify(Report.ProvisionalScore(result, DemoLayout.FixtureKey) is null,
    "no aggregate score with review rows");
var csv = Report.Csv(result, DemoLayout.FixtureKey);
Verify(csv.Contains("BSS-DEMO-10-V1,2,Multiple,,B,review,") &&
    csv.Contains("BSS-DEMO-10-V1,4,Uncertain,,D,review,") &&
    csv.Split("\r\n", StringSplitOptions.RemoveEmptyEntries).Length == 11,
    "review CSV contains ten rows with invariant numeric values and no guessed answers");
Verify(Report.TryParseKey("a b c d a b c d a b", out var key) &&
    key == DemoLayout.FixtureKey && !Report.TryParseKey("A/B/C/D", out _) &&
    Report.TryParseKey("  ", out key) && key is null,
    "optional answer key normalized, invalid key blocked");

var perfect = TemplateScanner.Scan(SyntheticForm.Create(
    DemoLayout.FixtureKey.Select((c, i) => new DemoMark(i + 1, c))));
Verify(Report.ProvisionalScore(perfect, DemoLayout.FixtureKey) == 10 &&
    Report.ProvisionalScore(perfect, "BAAAABCDAB") == 6 &&
    Report.ProvisionalScore(perfect, null) is null,
    "provisional score only for fully clear, keyed sheets");
var doubled = TemplateScanner.Scan(Transform(example, 1700, 2200, (x, y) => (x / 2, y / 2)));
Verify(doubled.Accepted && doubled.Answers.Select(x => x.Status).SequenceEqual(result.Answers.Select(x => x.Status)),
    "same synthetic sheet at 2x resolution");
var shifted = TemplateScanner.Scan(Transform(example, 850, 1100, (x, y) => (x - 7, y + 8),
    b => (byte)(233 - (255 - b) * .88)));
Verify(shifted.Accepted && shifted.Answers[0].Choice == 'A' && shifted.Answers[3].Status == AnswerStatus.Uncertain,
    "slightly shifted full sheet calibrated under uniform tone change");
Verify(!TemplateScanner.Scan(Transform(example, 850, 1100, (x, y) => (849 - x, y))).Accepted,
    "mirror orientation rejected");
Verify(!TemplateScanner.Scan(Transform(example, 850, 1100, (x, y) => (849 - x, 1099 - y))).Accepted,
    "upside-down orientation rejected");
Verify(!TemplateScanner.Scan(Transform(example, 760, 1000, (x, y) => (x + 86, y + 40))).Accepted,
    "partial crop rejected");
var rotated = Transform(example, 850, 1100, (x, y) =>
    ((int)Math.Round(x + (y - 550) * .019), (int)Math.Round(y - (x - 425) * .019)));
Verify(!TemplateScanner.Scan(rotated).Accepted, "significantly skewed sheet rejected");
Verify(!TemplateScanner.Scan(Transform(example, 850, 1100, (x, y) => (x, y),
    b => (byte)(100 + b * .25))).Accepted, "weak contrast rejected");
var damaged = example.CopyPixels();
for (var y = 275; y < 330; y++)
for (var x = 325; x < 735; x++) damaged[y * 850 + x] = 255;
var rejected = TemplateScanner.Scan(new GrayImage(850, 1100, damaged));
Verify(!rejected.Accepted && rejected.Answers.Count == 0, "missing bubble contours reject a wrong layout");
var exportDenied = false;
try { Report.Csv(rejected, null); }
catch (InvalidOperationException) { exportDenied = true; }
Verify(exportDenied, "rejected forms cannot be exported");

if (args.Length == 2 && args[0] == "--samples")
{
    Directory.CreateDirectory(args[1]);
    using (var b = File.Create(Path.Combine(args[1], "bss-demo-10-v1-blank.png"))) SyntheticForm.WritePng(blank, b);
    using (var m = File.Create(Path.Combine(args[1], "bss-demo-10-v1-marked.png"))) SyntheticForm.WritePng(example, m);
    File.WriteAllText(Path.Combine(args[1], "marked-expected.csv"), csv);
    Console.WriteLine("Synthetic fixtures written.");
}
