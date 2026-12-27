using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media;
using Microsoft.UI.Xaml.Shapes;
using Windows.Foundation;
using Windows.UI;

namespace SonicStudio.WinUI.Controls;

/// <summary>
/// GPU-composited WinUI 3 DirectComposition sparkline using Polyline + translucent area Polygon.
/// </summary>
public sealed class SparklineControl : UserControl
{
    private readonly Canvas _canvas;
    private readonly Polyline _line;
    private readonly Polygon _area;
    private IReadOnlyList<double> _points = [];
    private double? _minOverride;
    private double? _maxOverride;

    public SparklineControl()
    {
        Height = 52;
        MinWidth = 120;
        HorizontalAlignment = HorizontalAlignment.Stretch;

        _area = new Polygon
        {
            StrokeThickness = 0
        };
        _line = new Polyline
        {
            StrokeThickness = 2.0,
            StrokeLineJoin = PenLineJoin.Round,
            StrokeStartLineCap = PenLineCap.Round,
            StrokeEndLineCap = PenLineCap.Round
        };

        _canvas = new Canvas
        {
            HorizontalAlignment = HorizontalAlignment.Stretch,
            VerticalAlignment = VerticalAlignment.Stretch
        };
        _canvas.Children.Add(_area);
        _canvas.Children.Add(_line);
        _canvas.SizeChanged += (_, _) => Redraw();

        Content = _canvas;
        SetAccentColor(Color.FromArgb(255, 56, 189, 248));
    }

    public void SetAccentColor(Color color)
    {
        _line.Stroke = new SolidColorBrush(color);
        _area.Fill = new SolidColorBrush(Color.FromArgb(42, color.R, color.G, color.B));
    }

    public void SetPoints(IReadOnlyList<double> points, double? min = null, double? max = null)
    {
        _points = points;
        _minOverride = min;
        _maxOverride = max;
        Redraw();
    }

    private void Redraw()
    {
        double w = _canvas.ActualWidth;
        double h = _canvas.ActualHeight;
        if (w < 8 || h < 8 || _points.Count < 2)
        {
            _line.Points.Clear();
            _area.Points.Clear();
            return;
        }

        double min = _minOverride ?? _points.Min();
        double max = _maxOverride ?? _points.Max();
        if (Math.Abs(max - min) < 0.0001)
        {
            max = min + 1.0;
        }

        const double padY = 4.0;
        double usableH = Math.Max(4.0, h - (padY * 2.0));
        double stepX = w / (_points.Count - 1);

        PointCollection linePts = [];
        PointCollection areaPts = [new Point(0, h)];

        for (int i = 0; i < _points.Count; i++)
        {
            double norm = Math.Clamp((_points[i] - min) / (max - min), 0.0, 1.0);
            double x = i * stepX;
            double y = h - padY - (norm * usableH);
            Point pt = new(x, y);
            linePts.Add(pt);
            areaPts.Add(pt);
        }

        areaPts.Add(new Point(w, h));
        _line.Points = linePts;
        _area.Points = areaPts;
    }
}
