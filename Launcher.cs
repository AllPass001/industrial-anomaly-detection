using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Text;
using System.Windows.Forms;

internal static class Launcher
{
    [STAThread]
    private static int Main()
    {
        string folder = AppDomain.CurrentDomain.BaseDirectory;
        string python = @"D:\anaconda\python.exe";
        if (!File.Exists(python))
        {
            ShowError("找不到本机的 Python 环境 D:\\anaconda\\python.exe。");
            return 1;
        }

        string temporary = Path.Combine(Path.GetTempPath(), "inspection-" + Guid.NewGuid().ToString("N"));
        string archive = Path.Combine(temporary, "workbench.pyz");
        try
        {
            Directory.CreateDirectory(temporary);
            using (Stream payload = Assembly.GetExecutingAssembly().GetManifestResourceStream("Workbench"))
            using (FileStream file = new FileStream(archive, FileMode.CreateNew, FileAccess.Write))
            {
                payload.CopyTo(file);
            }

            var start = new ProcessStartInfo(python);
            start.Arguments = "-B \"" + archive + "\"";
            start.WorkingDirectory = folder;
            start.UseShellExecute = false;
            start.CreateNoWindow = true;
            start.RedirectStandardError = true;
            start.StandardErrorEncoding = Encoding.UTF8;
            start.EnvironmentVariables["PYTHONUTF8"] = "1";
            start.EnvironmentVariables["INSPECTION_APP_DIR"] = folder;

            using (Process run = Process.Start(start))
            {
                string errors = run.StandardError.ReadToEnd();
                run.WaitForExit();
                if (run.ExitCode != 0)
                {
                    string data = Path.Combine(folder, "数据");
                    Directory.CreateDirectory(data);
                    string log = Path.Combine(data, "启动错误.txt");
                    File.WriteAllText(log, errors, Encoding.UTF8);
                    ShowError("程序未能正常结束。错误详情已写入\n" + log);
                }
                return run.ExitCode;
            }
        }
        catch (Exception error)
        {
            ShowError(error.Message);
            return 1;
        }
        finally
        {
            try
            {
                File.Delete(archive);
                if (Directory.Exists(temporary))
                    Directory.Delete(temporary);
            }
            catch (IOException) { }
            catch (UnauthorizedAccessException) { }
        }
    }

    private static void ShowError(string message)
    {
        MessageBox.Show(message, "工业异常检测", MessageBoxButtons.OK, MessageBoxIcon.Error);
    }
}
