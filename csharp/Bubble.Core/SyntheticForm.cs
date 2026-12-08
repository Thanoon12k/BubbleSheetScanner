using System.Buffers.Binary;
using System.IO.Compression;
using System.Text;

namespace Bubble.Core;

public record DemoMark(int Question, char Choice, byte Gray = 22);

public static class SyntheticForm
{
    public static GrayImage Create(IEnumerable<DemoMark>? marks = null)
    {
        const int width = DemoLayout.Width, height = DemoLayout.Height;
        var pixels = new byte[width * height];
        Array.Fill(pixels, (byte)255);

        void Pixel(int x, int y, byte value = 18)
        {
            if ((uint)x < width && (uint)y < height)
                pixels[y * width + x] = value;
        }

        void Rect(int x, int y, int w, int h, byte value = 18)
        {
            for (var iy = y; iy < y + h; iy++)
            for (var ix = x; ix < x + w; ix++)
                Pixel(ix, iy, value);
        }

        void Text(int x, int y, string label, int scale)
        {
            foreach (var ch in label)
            {
                if (TinyLetters.TryGetValue(ch, out var pattern))
                    for (var ry = 0; ry < 7; ry++)
                    for (var rx = 0; rx < 5; rx++)
                        if (((pattern >> ((6 - ry) * 5 + 4 - rx)) & 1) != 0)
                            Rect(x + rx * scale, y + ry * scale, scale, scale);
                x += 6 * scale;
            }
        }

        void Disc(int x, int y, int r, byte value, int inner = 0)
        {
            for (var dy = -r; dy <= r; dy++)
            for (var dx = -r; dx <= r; dx++)
                if (dx * dx + dy * dy <= r * r && dx * dx + dy * dy >= inner * inner)
                    Pixel(x + dx, y + dy, value);
        }

        Rect(8, 8, width - 16, 2); Rect(8, height - 10, width - 16, 2);
        Rect(8, 8, 2, height - 16); Rect(width - 10, 8, 2, height - 16);
        foreach (var (x, y) in DemoLayout.Anchors)
            Rect(x - DemoLayout.MarkerHalf, y - DemoLayout.MarkerHalf,
                2 * DemoLayout.MarkerHalf + 1, 2 * DemoLayout.MarkerHalf + 1);

        Text(127, 98, "OMR DEMO", 7);
        Text(131, 160, "FILL ONE BUBBLE PER ROW", 3);
        Text(131, 190, "FORM 10 V1 - SYNTHETIC", 3);
        Text(290, 1037, "BSS DEMO 10 V1", 3);

        for (var i = 0; i < DemoLayout.Signature.Length; i++)
            if (DemoLayout.Signature[i] == 1) Rect(514 + i * 25, 182, 13, 13);
        for (var choice = 0; choice < DemoLayout.Choices.Length; choice++)
        {
            var (x, _) = DemoLayout.Bubble(1, choice);
            Text(x - 8, 235, DemoLayout.Choices[choice].ToString(), 4);
        }

        for (var q = 1; q <= DemoLayout.Questions; q++)
        {
            var (_, row) = DemoLayout.Bubble(q, 0);
            Text(153, row - 13, q.ToString("00"), 4);
            for (var i = 0; i < DemoLayout.Choices.Length; i++)
            {
                var (x, y) = DemoLayout.Bubble(q, i);
                Disc(x, y, DemoLayout.Radius + 2, 18, DemoLayout.Radius - 2);
            }
        }

        if (marks is not null)
            foreach (var mark in marks)
            {
                var (x, y) = DemoLayout.Bubble(mark.Question, DemoLayout.Choices.IndexOf(mark.Choice));
                Disc(x, y, 13, mark.Gray);
            }
        return new GrayImage(width, height, pixels);
    }

    public static GrayImage MarkedExample() => Create(
    [
        new(1, 'A'), new(2, 'B'), new(2, 'C'),
        new(4, 'D', 143), new(5, 'A'), new(5, 'C', 180),
        new(6, 'B'), new(7, 'C'), new(8, 'D'),
        new(9, 'A'), new(10, 'B'),
    ]);

    private static readonly Dictionary<char, ulong> TinyLetters = new()
    {
        ['0'] = Bits(14, 17, 19, 21, 25, 17, 14),
        ['1'] = Bits(4, 12, 4, 4, 4, 4, 14),
        ['2'] = Bits(14, 17, 1, 2, 4, 8, 31),
        ['3'] = Bits(30, 1, 1, 14, 1, 1, 30),
        ['4'] = Bits(2, 6, 10, 18, 31, 2, 2),
        ['5'] = Bits(31, 16, 16, 30, 1, 1, 30),
        ['6'] = Bits(6, 8, 16, 30, 17, 17, 14),
        ['7'] = Bits(31, 1, 2, 4, 8, 8, 8),
        ['8'] = Bits(14, 17, 17, 14, 17, 17, 14),
        ['9'] = Bits(14, 17, 17, 15, 1, 2, 12),
        ['A'] = Bits(14, 17, 17, 31, 17, 17, 17),
        ['B'] = Bits(30, 17, 17, 30, 17, 17, 30),
        ['C'] = Bits(14, 17, 16, 16, 16, 17, 14),
        ['D'] = Bits(30, 17, 17, 17, 17, 17, 30),
        ['E'] = Bits(31, 16, 16, 30, 16, 16, 31),
        ['F'] = Bits(31, 16, 16, 30, 16, 16, 16),
        ['G'] = Bits(14, 17, 16, 23, 17, 17, 14),
        ['H'] = Bits(17, 17, 17, 31, 17, 17, 17),
        ['I'] = Bits(14, 4, 4, 4, 4, 4, 14),
        ['J'] = Bits(7, 2, 2, 2, 2, 18, 12),
        ['K'] = Bits(17, 18, 20, 24, 20, 18, 17),
        ['L'] = Bits(16, 16, 16, 16, 16, 16, 31),
        ['M'] = Bits(17, 27, 21, 21, 17, 17, 17),
        ['N'] = Bits(17, 25, 21, 19, 17, 17, 17),
        ['O'] = Bits(14, 17, 17, 17, 17, 17, 14),
        ['P'] = Bits(30, 17, 17, 30, 16, 16, 16),
        ['Q'] = Bits(14, 17, 17, 17, 21, 18, 13),
        ['R'] = Bits(30, 17, 17, 30, 20, 18, 17),
        ['S'] = Bits(15, 16, 16, 14, 1, 1, 30),
        ['T'] = Bits(31, 4, 4, 4, 4, 4, 4),
        ['U'] = Bits(17, 17, 17, 17, 17, 17, 14),
        ['V'] = Bits(17, 17, 17, 17, 17, 10, 4),
        ['W'] = Bits(17, 17, 17, 21, 21, 21, 10),
        ['X'] = Bits(17, 17, 10, 4, 10, 17, 17),
        ['Y'] = Bits(17, 17, 10, 4, 4, 4, 4),
        ['Z'] = Bits(31, 1, 2, 4, 8, 16, 31),
        ['-'] = Bits(0, 0, 0, 14, 0, 0, 0),
    };

    private static ulong Bits(params int[] rows) =>
        rows.Aggregate(0UL, (bits, row) => (bits << 5) | (uint)row);

    // Creates a standard grayscale PNG without platform-specific image libraries.
    public static void WritePng(GrayImage image, Stream output)
    {
        output.Write([137, 80, 78, 71, 13, 10, 26, 10]);
        Span<byte> header = stackalloc byte[13];
        header.Clear();
        BinaryPrimitives.WriteInt32BigEndian(header, image.Width);
        BinaryPrimitives.WriteInt32BigEndian(header[4..], image.Height);
        header[8] = 8;
        Chunk("IHDR", header, output);
        Span<byte> dpi = stackalloc byte[9];
        BinaryPrimitives.WriteInt32BigEndian(dpi, 3937);
        BinaryPrimitives.WriteInt32BigEndian(dpi[4..], 3937);
        dpi[8] = 1;
        Chunk("pHYs", dpi, output);
        using var compressed = new MemoryStream();
        using (var deflate = new ZLibStream(compressed, CompressionLevel.Optimal, leaveOpen: true))
            for (var y = 0; y < image.Height; y++)
            {
                deflate.WriteByte(0);
                deflate.Write(image.Row(y));
            }
        Chunk("IDAT", compressed.ToArray(), output);
        Chunk("IEND", ReadOnlySpan<byte>.Empty, output);
    }

    private static void Chunk(string type, ReadOnlySpan<byte> data, Stream output)
    {
        Span<byte> packet = stackalloc byte[4];
        BinaryPrimitives.WriteInt32BigEndian(packet, data.Length);
        output.Write(packet);
        var label = Encoding.ASCII.GetBytes(type);
        output.Write(label);
        output.Write(data);
        var crc = uint.MaxValue;
        foreach (var value in label) crc = UpdateCrc(crc, value);
        foreach (var value in data) crc = UpdateCrc(crc, value);
        BinaryPrimitives.WriteUInt32BigEndian(packet, crc ^ uint.MaxValue);
        output.Write(packet);
    }

    private static uint UpdateCrc(uint crc, byte value)
    {
        crc ^= value;
        for (var i = 0; i < 8; i++)
            crc = (crc >> 1) ^ ((crc & 1) != 0 ? 0xedb88320u : 0);
        return crc;
    }
}
