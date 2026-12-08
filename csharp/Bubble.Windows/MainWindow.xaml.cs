using System.IO;
using System.Text;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using Bubble.Core;
using Microsoft.Win32;

namespace Bubble.Windows;

public partial class MainWindow : Window
{
    private const long InputByteLimit = 24L * 1024 * 1024;
    private readonly GrayImage _blank = SyntheticForm.Create();
    private ScanResult? _last;

    public MainWindow()
    {
        InitializeComponent();
        KeyBox.TextChanged += (_, _) => PresentResults();
        PresentBlank();
    }

    private void ShowBlank(object sender, RoutedEventArgs args) => PresentBlank();

    private void PresentBlank()
    {
        _last = null;
        SheetPreview.Source = ToBitmap(_blank);
        StatusText.Text = "احفظ أو اطبع النموذج الكامل، ظلّل دائرة بالقلم، وامسح الورقة مستقيمة. لازم تبقى علامات الزوايا داخل الصورة.";
        PresentResults();
    }

    private void ShowExample(object sender, RoutedEventArgs args)
    {
        KeyBox.Text = DemoLayout.FixtureKey;
        Analyze(SyntheticForm.MarkedExample(), "العينة الاصطناعية");
    }

    private async void OpenSheet(object sender, RoutedEventArgs args)
    {
        var dialog = new OpenFileDialog
        {
            Filter = "صورة النموذج |*.png;*.jpg;*.jpeg;*.bmp",
            CheckFileExists = true,
            Multiselect = false,
        };
        if (dialog.ShowDialog(this) != true) return;
        if (sender is Button button) button.IsEnabled = false;
        _last = null;
        PresentResults();
        StatusText.Text = "جاري فتح صورة النموذج…";
        try
        {
            var image = await Task.Run(() => ReadImage(dialog.FileName));
            KeyBox.Clear();
            Analyze(image, "الصورة المختارة");
        }
        catch (Exception e) when (e is IOException or NotSupportedException or
            ArgumentException or FormatException or UnauthorizedAccessException)
        {
            SheetPreview.Source = null;
            StatusText.Text = "ما قدرنا نقرأ الصورة. اختار PNG أو JPG أو BMP سليمة، أقل من ٢٤ ميگابكسل و٢٤ MiB.";
        }
        finally
        {
            if (sender is Button activeButton) activeButton.IsEnabled = true;
        }
    }

    private void Analyze(GrayImage image, string label)
    {
        SheetPreview.Source = ToBitmap(image);
        _last = TemplateScanner.Scan(image);
        StatusText.Text = _last.Accepted
            ? label + ": علامات النموذج والاتجاه راجعتها الأداة. افحص صفوف المراجعة بنفسك."
            : "مرفوض: " + ExplainRejection(_last.Rejection!);
        PresentResults();
    }

    private void PresentResults()
    {
        ExportButton.IsEnabled = false;
        ResultGrid.ItemsSource = null;
        if (_last is null)
        {
            SummaryText.Text = "اختار صورة من نفس النموذج أو جرّب العينة المعلّمة.";
            return;
        }
        if (!_last.Accepted)
        {
            SummaryText.Text = "ماكو كشف أو درجة للصور المرفوضة.";
            return;
        }
        var validKey = Report.TryParseKey(KeyBox.Text, out var key);
        var review = _last.Answers.Count(a => a.Status != AnswerStatus.Valid);
        ResultGrid.ItemsSource = _last.Answers.Select(a =>
        {
            char? expected = validKey && key is not null ? key[a.Question - 1] : null;
            var match = a.Status != AnswerStatus.Valid ? "راجع" :
                expected is null ? "—" : a.Choice == expected ? "نعم" : "لا";
            return new DisplayRow(a.Question, Translate(a.Status), a.Choice?.ToString() ?? "—",
                expected?.ToString() ?? "—", match);
        }).ToList();
        if (!validKey)
        {
            SummaryText.Text = "المفتاح لازم يكون ١٠ حروف A أو B أو C أو D. صححه حتى تقدر تصدّر.";
            return;
        }
        var provisional = Report.ProvisionalScore(_last, key);
        SummaryText.Text = review > 0
            ? $"{review} من ١٠ تحتاج مراجعة أو فارغة. ما حسبنا درجة."
            : provisional is int score
                ? $"مطابقة تجريبية مع المفتاح: {score} / 10."
                : "الخيارات واضحة. ماكو مفتاح للمقارنة.";
        ExportButton.IsEnabled = true;
    }

    private void SaveBlank(object sender, RoutedEventArgs args)
    {
        var dialog = new SaveFileDialog { Filter = "PNG |*.png", FileName = "BSS-DEMO-10-V1.png" };
        if (dialog.ShowDialog(this) != true) return;
        try
        {
            using var file = File.Create(dialog.FileName);
            SyntheticForm.WritePng(_blank, file);
            StatusText.Text = "انحفظ نموذج PNG كامل للطباعة.";
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            MessageBox.Show(this, "ما انحفظ النموذج. جرّب مجلد ثاني.", Title);
        }
    }

    private void PrintBlank(object sender, RoutedEventArgs args)
    {
        var dialog = new PrintDialog();
        if (dialog.ShowDialog() != true) return;
        try
        {
            var pageWidth = dialog.PrintableAreaWidth;
            var pageHeight = dialog.PrintableAreaHeight;
            var scale = Math.Min(pageWidth / DemoLayout.Width, pageHeight / DemoLayout.Height);
            Image visual = new()
            {
                Source = ToBitmap(_blank), Width = DemoLayout.Width * scale,
                Height = DemoLayout.Height * scale, Stretch = Stretch.Fill,
                HorizontalAlignment = HorizontalAlignment.Center, VerticalAlignment = VerticalAlignment.Center,
            };
            var frame = new Grid
            {
                Width = pageWidth, Height = pageHeight, Background = Brushes.White,
                FlowDirection = FlowDirection.LeftToRight,
            };
            frame.Children.Add(visual);
            frame.Measure(new Size(pageWidth, pageHeight));
            frame.Arrange(new Rect(0, 0, pageWidth, pageHeight));
            frame.UpdateLayout();
            dialog.PrintVisual(frame, DemoLayout.TemplateId + " synthetic form");
            StatusText.Text = "انرسل النموذج الفارغ للطابعة. عند المسح، قص عند إطار النموذج الخارجي وخلي الزوايا كاملة.";
        }
        catch (Exception e) when (e is InvalidOperationException or System.Printing.PrintQueueException)
        {
            MessageBox.Show(this, "ما اكتملت الطباعة. تقدر تحفظ قالب PNG وتطبعه من برنامج عرض الصور.", Title);
        }
    }

    private void ExportCsv(object sender, RoutedEventArgs args)
    {
        if (_last is not { Accepted: true } last || !Report.TryParseKey(KeyBox.Text, out var key)) return;
        var dialog = new SaveFileDialog { Filter = "CSV |*.csv", FileName = "bubble-demo-review.csv" };
        if (dialog.ShowDialog(this) != true) return;
        try
        {
            File.WriteAllText(dialog.FileName, Report.Csv(last, key), new UTF8Encoding(true));
            StatusText.Text = "انحفظ CSV للمراجعة. الحقول غير المؤكدة ما بيها تخمين أو درجة.";
        }
        catch (Exception e) when (e is IOException or UnauthorizedAccessException)
        {
            MessageBox.Show(this, "ما انحفظ CSV. جرّب مجلد ثاني.", Title);
        }
    }

    private static GrayImage ReadImage(string filename)
    {
        var extension = Path.GetExtension(filename).ToLowerInvariant();
        if (extension is not (".png" or ".jpg" or ".jpeg" or ".bmp"))
            throw new NotSupportedException();
        using var stream = File.Open(filename, FileMode.Open, FileAccess.Read, FileShare.Read);
        if (stream.Length <= 0 || stream.Length > InputByteLimit)
            throw new IOException("Input exceeds file limit.");
        var decoder = BitmapDecoder.Create(stream, BitmapCreateOptions.PreservePixelFormat, BitmapCacheOption.OnDemand);
        if (decoder is not PngBitmapDecoder && decoder is not JpegBitmapDecoder && decoder is not BmpBitmapDecoder)
            throw new NotSupportedException();
        if (decoder.Frames.Count != 1)
            throw new NotSupportedException("Only one frame is allowed.");
        var source = decoder.Frames[0];
        if ((long)source.PixelWidth * source.PixelHeight > GrayImage.MaxPixels)
            throw new NotSupportedException("Input exceeds resolution limit.");
        var gray = new FormatConvertedBitmap(source, PixelFormats.Gray8, null, 0d);
        var data = new byte[gray.PixelWidth * gray.PixelHeight];
        gray.CopyPixels(data, gray.PixelWidth, 0);
        return new GrayImage(gray.PixelWidth, gray.PixelHeight, data);
    }

    private static BitmapSource ToBitmap(GrayImage image) =>
        BitmapSource.Create(image.Width, image.Height, 100, 100, PixelFormats.Gray8, null, image.CopyPixels(), image.Width);

    private static string Translate(AnswerStatus status) => status switch
    {
        AnswerStatus.Blank => "فارغ",
        AnswerStatus.Valid => "اختيار واضح",
        AnswerStatus.Multiple => "أكثر من اختيار",
        _ => "غير واضح",
    };

    private static string ExplainRejection(string reason) => reason switch
    {
        "image_too_small" => "الصورة أصغر من 425×550. امسحها بدقة أعلى.",
        "page_aspect" => "نسبة العرض والارتفاع تختلف عن القالب. خَل الإطار الكامل بوضع طولي.",
        "registration" => "علامة زاوية ناقصة أو مو بمكانها. أعد المسح والإطار كامل.",
        "page_rotation" => "الورقة مائلة. عدّلها حتى تكون مستقيمة.",
        "page_crop_or_scale" => "الأبعاد بين علامات الزوايا غير متوقعة. راجع القص والتمدد.",
        "illumination" => "الإضاءة أو التباين ضعيف أو مو متساوي.",
        "template_signature" => "اتجاه مقلوب أو نموذج مختلف عن BSS-DEMO-10-V1.",
        _ => "مواقع الدوائر ما تطابق النموذج التجريبي.",
    };

    public sealed record DisplayRow(int Question, string Status, string Answer, string Expected, string Match);
}
