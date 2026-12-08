# Bubble Sheet Scanner | نسخة C# / Windows

تطبيق WPF مستقل بـ C# و.NET 10 يقرأ تظليل دوائر الاختيارات (OMR) **لقالب واحد مولّد هنا**. مجلد `csharp/` منفصل؛ تشغيله لا يعدّل تطبيق Python/OpenCV الأصلي ولا ملفاته أو نتائجه.

## جرّبها

1. افتح التطبيق واضغط **جرّب ورقة معلّمة** حتى تشوف الحالات المعلّمة والفارغة وغير الواضحة.
2. تقدر تطبع أو تحفظ **نموذج PNG** للقالب **BSS-DEMO-10-V1**. ظلّل دائرة واحدة بالكامل لكل صف؛ لا تكتب اسم أو رقم طالب. الخانة الفارغة، أكثر من علامة، أو علامة خفيفة تُعرض للمراجعة وما تتحول إلى اختيار بالتخمين.
3. امسح النموذج بوضع طولي مستقيم. حافظ على الإطار الخارجي وعلامات الزوايا الأربع والتوقيع المربّع. إذا الطابعة تضيف هوامش، قص حول الإطار الخارجي المطبوع بدون قطع العلامات. يفضّل 150–300 DPI وصورة PNG أو JPG أو BMP بإضاءة متساوية.
4. اضغط **فتح صورة النموذج**. عند الحاجة اكتب مفتاحاً من ١٠ أحرف A–D. إذا كل الإجابات واضحة، يعرض التطبيق عدد المطابقات بشكل تجريبي، وإلا يمتنع عن الدرجة. **تصدير CSV** يبيّن الجزء الذي يتطلب مراجعة لكل سؤال.

## تشغيل وبناء

على Windows مع [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0)، من داخل `csharp`:

```powershell
dotnet run --project Bubble.Windows/Bubble.Windows.csproj
```

لبناء تطبيق Windows x64 مستقل عن تثبيت .NET:

```powershell
dotnet publish Bubble.Windows/Bubble.Windows.csproj -c Release -r win-x64 --self-contained true -p:PublishSingleFile=true -p:IncludeNativeLibrariesForSelfExtract=true -p:EnableCompressionInSingleFile=true -p:DebugType=None -p:DebugSymbols=false
```

المسار الافتراضي `Bubble.Windows/bin/Release/net10.0-windows/win-x64/publish`. شغّل `BubbleSheetScanner.CSharp.exe`. هذا ملف تجربة مباشر، مو مُثبِّت أو إصدار متجر. يحتاج Windows x64.

## اختبار النواة وتوليد النماذج

اختبارات النواة تشتغل على أي بيئة تدعم .NET 10، دون حزم خارجية:

```sh
dotnet run --project tests/Bubble.Core.Tests/Bubble.Core.Tests.csproj -c Release
dotnet run --project tests/Bubble.Core.Tests/Bubble.Core.Tests.csproj -c Release -- --samples samples
```

| ملف العينة | المحتوى |
| --- | --- |
| `samples/bss-demo-10-v1-blank.png` | نموذج فارغ قابل للطباعة، 10 صفوف × 4 دوائر |
| `samples/bss-demo-10-v1-marked.png` | علامات افتراضية مع حالات فارغة ومتعددة وضعيفة |
| `samples/marked-expected.csv` | تقرير متوقّع للعينة باستخدام المفتاح التجريبي `ABCDABCDAB` |

البرنامج يحاذي القالب باستخدام مواقع علامات الزوايا ويختبر اتجاه وتوقيع القالب وشكل الدوائر. يرفض الصور المقصوصة أو المقلوبة أو المائلة أو الضعيفة التي لا تجتاز الشروط. يدعم انزياحاً بسيطاً وتغيير الدقة ضمن نفس النسبة؛ لا يُصلح المنظور ولا يكتشف قوالب أخرى، وألوان الصورة أو قلم خفيف قد تسبب مراجعة. قيم التعبئة في CSV مؤشرات هندسية وليست احتمالات ذكاء اصطناعي.

هذه **نسخة استعراض**، ليست نظام درجات معتمداً. لا مسح ملفات PDF أو معالجة دفعات أو تخصيص القالب أو أسماء طلاب أو شبكة. لمعالجة اختبارات حقيقية يلزم قياس الدقة على صور ماسحات وطابعات ممثلة ومراجعة النتائج البشرية قبل الاعتماد.
