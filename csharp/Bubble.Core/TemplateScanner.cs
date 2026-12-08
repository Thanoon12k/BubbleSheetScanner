namespace Bubble.Core;

public static class TemplateScanner
{
    public static ScanResult Scan(GrayImage image)
    {
        ArgumentNullException.ThrowIfNull(image);
        if (image.Width < 425 || image.Height < 550)
            return Reject("image_too_small");
        var nominalX = image.Width / (double)DemoLayout.Width;
        var nominalY = image.Height / (double)DemoLayout.Height;
        if (Math.Abs(nominalX / nominalY - 1) > .035)
            return Reject("page_aspect");
        var anchors = new (double X, double Y)[4];
        for (var i = 0; i < anchors.Length; i++)
        {
            var (x, y) = DemoLayout.Anchors[i];
            if (!FindMarker(image, x * nominalX, y * nominalY, nominalX, nominalY, out anchors[i]))
                return Reject("registration");
        }

        var tl = anchors[0];
        var tr = anchors[1];
        var bl = anchors[2];
        var br = anchors[3];
        if (Math.Abs(tl.Y - tr.Y) > 5 * nominalY ||
            Math.Abs(bl.Y - br.Y) > 5 * nominalY ||
            Math.Abs(tl.X - bl.X) > 5 * nominalX ||
            Math.Abs(tr.X - br.X) > 5 * nominalX)
            return Reject("page_rotation");

        var left = (tl.X + bl.X) / 2;
        var right = (tr.X + br.X) / 2;
        var top = (tl.Y + tr.Y) / 2;
        var bottom = (bl.Y + br.Y) / 2;
        var scaleX = (right - left) / 718;
        var scaleY = (bottom - top) / 968;
        if (Math.Abs(scaleX / nominalX - 1) > .035 ||
            Math.Abs(scaleY / nominalY - 1) > .035)
            return Reject("page_crop_or_scale");
        var frame = new Frame(left - scaleX * 66, top - scaleY * 66, scaleX, scaleY);

        var ink = DemoLayout.Anchors.Average(anchor => Disc(image, frame, anchor.X, anchor.Y, 7));
        double[] paperSamples =
        [
            Disc(image, frame, 260, 299, 10), Disc(image, frame, 530, 398, 10),
            Disc(image, frame, 410, 520, 10), Disc(image, frame, 770, 711, 10),
            Disc(image, frame, 410, 825, 10), Disc(image, frame, 680, 972, 10),
        ];
        var paper = paperSamples.Average();
        if (paper < 178 || ink > 110 || paper - ink < 90 ||
            paperSamples.Max() - paperSamples.Min() > 45)
            return Reject("illumination");

        for (var i = 0; i < DemoLayout.Signature.Length; i++)
        {
            var expected = DemoLayout.Signature[i];
            var sample = Disc(image, frame, 520 + i * 25, 188, 4);
            var dark = Darkness(sample, paper, ink);
            if ((expected == 1 && dark < .75) || (expected == 0 && dark > .12))
                return Reject("template_signature");
        }

        var answers = new List<SheetAnswer>(DemoLayout.Questions);
        var outlineCount = 0;
        for (var q = 1; q <= DemoLayout.Questions; q++)
        {
            var fills = new double[DemoLayout.Choices.Length];
            for (var option = 0; option < fills.Length; option++)
            {
                var (x, y) = DemoLayout.Bubble(q, option);
                fills[option] = Darkness(Disc(image, frame, x, y, 10), paper, ink);
                if (Darkness(Ring(image, frame, x, y, DemoLayout.Radius), paper, ink) >= .43)
                    outlineCount++;
            }
            answers.Add(Classify(q, fills));
        }
        if (outlineCount < DemoLayout.Questions * DemoLayout.Choices.Length - 2)
            return Reject("invalid_bubble_layout");
        return new ScanResult(null, answers.AsReadOnly());
    }

    private static ScanResult Reject(string reason) => new(reason, Array.Empty<SheetAnswer>());

    private static SheetAnswer Classify(int number, double[] fills)
    {
        var ordered = Enumerable.Range(0, fills.Length).OrderByDescending(i => fills[i]).ToArray();
        var first = fills[ordered[0]];
        var second = fills[ordered[1]];
        if (first <= .11) return new(number, AnswerStatus.Blank, null, fills);
        if (first >= .50 && second >= .50) return new(number, AnswerStatus.Multiple, null, fills);
        if (first >= .55 && second <= .18) return new(number, AnswerStatus.Valid, DemoLayout.Choices[ordered[0]], fills);
        return new(number, AnswerStatus.Uncertain, null, fills);
    }

    private static double Darkness(double gray, double paper, double ink) =>
        Math.Clamp((paper - gray) / (paper - ink), 0, 1);

    private static bool FindMarker(GrayImage image, double ex, double ey, double sx, double sy,
        out (double X, double Y) center)
    {
        center = default;
        var spreadX = (int)Math.Ceiling(29 * sx);
        var spreadY = (int)Math.Ceiling(29 * sy);
        var expectedX = (int)Math.Round(ex);
        var expectedY = (int)Math.Round(ey);
        int count = 0, lowX = image.Width, highX = 0, lowY = image.Height, highY = 0;
        double sumX = 0, sumY = 0;
        for (var y = Math.Max(0, expectedY - spreadY); y <= Math.Min(image.Height - 1, expectedY + spreadY); y++)
        for (var x = Math.Max(0, expectedX - spreadX); x <= Math.Min(image.Width - 1, expectedX + spreadX); x++)
        {
            if (image[x, y] > 120) continue;
            count++;
            sumX += x;
            sumY += y;
            lowX = Math.Min(lowX, x);
            highX = Math.Max(highX, x);
            lowY = Math.Min(lowY, y);
            highY = Math.Max(highY, y);
        }
        if (count < 300 * sx * sy || count > 850 * sx * sy ||
            highX - lowX > 29 * sx + 1 || highY - lowY > 29 * sy + 1)
            return false;
        center = (sumX / count, sumY / count);
        return Math.Abs(center.X - ex) <= 16 * sx && Math.Abs(center.Y - ey) <= 16 * sy;
    }

    private static double Disc(GrayImage image, Frame frame, int x, int y, int radius)
    {
        int count = 0, sum = 0;
        for (var dy = -radius; dy <= radius; dy++)
        for (var dx = -radius; dx <= radius; dx++)
        {
            if (dx * dx + dy * dy > radius * radius) continue;
            sum += At(image, frame, x + dx, y + dy);
            count++;
        }
        return sum / (double)count;
    }

    private static double Ring(GrayImage image, Frame frame, int x, int y, int radius)
    {
        var sum = 0;
        for (var k = 0; k < 40; k++)
        {
            var a = k * Math.Tau / 40;
            for (var r = radius - 1; r <= radius + 1; r++)
                sum += At(image, frame, x + Math.Cos(a) * r, y + Math.Sin(a) * r);
        }
        return sum / 120.0;
    }

    private static byte At(GrayImage image, Frame frame, double x, double y)
    {
        var ix = Math.Clamp((int)Math.Round(frame.Tx + frame.Sx * x), 0, image.Width - 1);
        var iy = Math.Clamp((int)Math.Round(frame.Ty + frame.Sy * y), 0, image.Height - 1);
        return image[ix, iy];
    }

    private readonly record struct Frame(double Tx, double Ty, double Sx, double Sy);
}
