// Build from the project root with .NET Framework csc /out:Demo.exe scripts\Demo.cs
using System;
using System.Diagnostics;
using System.IO;

class Demo {
    static int Main(string[] args) {
        Console.OutputEncoding = System.Text.Encoding.UTF8;
        Console.WriteLine("Music CoTMix | Đang tải mô hình, vui lòng đợi...");
        try {
            var root = AppDomain.CurrentDomain.BaseDirectory;
            var python = Path.Combine(root, @".venv\Scripts\python.exe");
            if (!File.Exists(python))
                throw new FileNotFoundException("Hãy giữ Demo.exe trong thư mục dự án có sẵn .venv.");
            var start = new ProcessStartInfo(python, "-E -s -X utf8 -u -m scripts.run_demo") {
                WorkingDirectory = root, UseShellExecute = false
            };
            if (args.Length == 1 && args[0] == "--check") start.Arguments += " --check";
            using (var server = Process.Start(start)) {
                server.WaitForExit();
                if (server.ExitCode == 0) return 0;
            }
        } catch (Exception ex) {
            Console.Error.WriteLine(ex.Message);
        }
        Console.Error.WriteLine("Không thể chạy demo. Nhấn Enter để đóng.");
        if (args.Length == 0 && !Console.IsInputRedirected) Console.ReadLine();
        return 1;
    }
}
