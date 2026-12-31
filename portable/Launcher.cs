// .NET Framework WinForms shell. Only explicit buttons can launch the game or request input.
using System;
using System.Diagnostics;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.IO;
using System.Text;
using System.Threading.Tasks;
using System.Windows.Forms;

sealed class Banner : Panel
{
    public Banner() { DoubleBuffered = true; BackColor = Color.FromArgb(24, 34, 52); }
    protected override void OnPaint(PaintEventArgs e)
    {
        base.OnPaint(e);
        Graphics g = e.Graphics;
        g.SmoothingMode = SmoothingMode.AntiAlias;
        using (var p = new Pen(Color.FromArgb(42, 60, 83), 1))
            for (int i = 0; i < 9; i++)
                g.DrawArc(p, Width - 416 + i * 8, -116, 404, 198 + i * 12, 5, 179);
        using (var ink = new Pen(Color.FromArgb(127, 231, 201), 4))
        {
            g.DrawArc(ink, 30, 24, 41, 41, 142, 270);
            g.DrawLine(ink, 30, 69, 72, 19);
        }
    }
}

sealed class Launcher : Form
{
    static readonly string Root = AppDomain.CurrentDomain.BaseDirectory;
    static readonly string App = Path.Combine(Root, "app");
    static readonly string Runtime = Path.Combine(App, "runtime", "python.exe");
    static readonly Color Ink = Color.FromArgb(27, 40, 59);
    static readonly Color Sub = Color.FromArgb(85, 102, 123);
    static readonly Color Green = Color.FromArgb(9, 114, 94);
    static readonly Color Snow = Color.FromArgb(243, 246, 249);
    static readonly Color Rust = Color.FromArgb(170, 62, 37);
    static readonly Color Line = Color.FromArgb(211, 220, 229);
    readonly Label path, status;
    readonly TextBox log;
    readonly Button browse, materials, check, play, observe, live, stop, replay, data;
    readonly Panel controls;
    readonly bool local;
    bool busy, watching, stopping, closeAfter, ready;
    int session;
    string game, source;

    static Font Face(float size, bool bold)
    {
        return new Font("Microsoft YaHei UI", size, bold ? FontStyle.Bold : FontStyle.Regular);
    }
    static Label Caption(Control parent, string text, int x, int y, int w, int h,
                         float size, Color color, bool bold)
    {
        var c = new Label { Text = text, Bounds = new Rectangle(x,y,w,h), BackColor = Color.Transparent,
            ForeColor = color, Font = Face(size, bold), TextAlign = ContentAlignment.MiddleLeft,
            AutoEllipsis = true, UseMnemonic = false };
        parent.Controls.Add(c);
        return c;
    }
    static Button ActionButton(Control parent, string text, int x, int y, int w, Color bg, Color fg)
    {
        var b = new Button { Text = text, Bounds = new Rectangle(x,y,w,38), BackColor = bg, ForeColor = fg,
            Font = Face(10, true), FlatStyle = FlatStyle.Flat, Cursor = Cursors.Hand, UseVisualStyleBackColor = false };
        b.FlatAppearance.BorderSize = bg == Color.White ? 1 : 0;
        b.FlatAppearance.BorderColor = Line;
        b.FlatAppearance.MouseOverBackColor = bg == Color.White ? Snow : ControlPaint.Light(bg, .10f);
        parent.Controls.Add(b);
        return b;
    }
    static void Section(Control parent, string number, string title, int y)
    {
        Caption(parent, number, 24, y, 32, 27, 10.0f, Green, true);
        Caption(parent, title, 55, y, 194, 27, 11.5f, Ink, true);
    }

    public Launcher()
    {
        Text = "AiforSekiro  ·  R3 再战练习";
        Icon = Icon.ExtractAssociatedIcon(Application.ExecutablePath);
        Font = Face(10, false);
        AutoScaleMode = AutoScaleMode.Dpi;
        AutoScaleDimensions = new SizeF(96,96);
        ClientSize = new Size(868, 630);
        StartPosition = FormStartPosition.CenterScreen;
        FormBorderStyle = FormBorderStyle.FixedSingle;
        AutoScroll = true;
        MaximizeBox = false;
        BackColor = Snow;
        string marker = Path.Combine(App, "PORTABLE-R3");
        local = File.Exists(marker) && File.ReadAllText(marker).Trim() == "R3-20261231 Local";
        var header = new Banner { Bounds = new Rectangle(0,0,868,88) };
        Controls.Add(header);
        Caption(header, "AiforSekiro", 89, 10, 229, 42, 20, Color.White, true);
        Caption(header, "R3   /   再战练习", 93, 48, 310, 25, 10, Color.FromArgb(172,192,213), false);
        Caption(header, local ? "本地整包   ·   ME3 0.13.0" : "核心包   ·   自动练习",
                642, 16, 211, 27, 10, Color.FromArgb(127,231,201), true);
        Caption(header, "Windows x64   /   PC 1.06", 642, 43, 218, 23, 9, Color.FromArgb(191,207,224), false);

        controls = new Panel { Bounds = new Rectangle(24,106,820,225), BackColor = Color.White };
        Controls.Add(controls);
        Section(controls, "01", "游戏与环境", 12);
        Caption(controls, "自动识别 Steam 版只狼，练习时应用紫色武器、透明狼和循环回血。", 259, 12, 540, 27, 9, Sub, false);
        path = Caption(controls, "正在查找 Steam 游戏目录…", 24, 47, 379, 38, 9.5f, Ink, false);
        path.BackColor = Snow;
        path.Padding = new Padding(8,0,4,0);
        browse = ActionButton(controls, "选择游戏", 415, 47, 115, Color.White, Ink);
        materials = ActionButton(controls, "导入旧包", 542, 47, 118, Color.White, Ink);
        check = ActionButton(controls, "环境检查", 672, 47, 124, Ink, Color.White);
        Section(controls, "02", "再战练习", 100);
        Caption(controls, "先启动练习，再选择观察或实战。实战会发送按键并更新个人经验。", 259, 100, 540, 27, 9, Sub, false);
        play = ActionButton(controls, "启动练习", 24, 135, 181, Green, Color.White);
        observe = ActionButton(controls, "仅观察", 218, 135, 181, Color.White, Ink);
        live = ActionButton(controls, "实战训练", 412, 135, 181, Color.White, Rust);
        stop = ActionButton(controls, "停止并保存", 606, 135, 190, Color.White, Sub);
        Caption(controls, "封版库只读    /    弦一郎 17 场    ·    破戒僧 11 场    ·    永真 5 场", 24, 182, 516, 29, 9, Sub, false);
        status = Caption(controls, "准备中", 535, 181, 262, 29, 9, Green, true);
        status.TextAlign = ContentAlignment.MiddleRight;

        var pane = new Panel { Bounds = new Rectangle(24,347,820,256), BackColor = Color.White };
        Controls.Add(pane);
        Section(pane, "03", "运行记录", 16);
        replay = ActionButton(pane, "离线回放", 519, 11, 124, Color.White, Ink);
        data = ActionButton(pane, "打开个人目录", 655, 11, 141, Color.White, Ink);
        var output = new Panel { Bounds = new Rectangle(24,62,772,174), BackColor = Snow };
        pane.Controls.Add(output);
        log = new TextBox { Bounds = new Rectangle(13,10,754,154), Multiline = true, ReadOnly = true,
            BackColor = Snow, ForeColor = Ink, BorderStyle = BorderStyle.None, Font = Face(9.5f, false),
            ScrollBars = ScrollBars.Vertical, WordWrap = true, MaxLength = 0, TabStop = false };
        output.Controls.Add(log);
        Append(local ? "先打开 Steam 并退出原版游戏。点“环境检查”可核对安装，不会启动游戏或发按键。"
                     : "打开 Steam 并退出原版游戏。准备完成后直接点“启动练习”，新用户无需导入旧包。");
        Append("练习时使用 16∶9 窗口并保留战斗界面，选择再战后锁定敌人。");
        Append("攻击 / 防御使用鼠标左 / 右键，垫步为空格，跳跃为 Shift，锁定为 U，移动为 WASD。");
        Append("录制会占用磁盘。请预留足够空间，停止后等复盘完成再关闭。");
        SetBusy(true, false);
        Shown += async (s,e) => await Locate();
        browse.Click += async (s,e) => await Browse();
        materials.Click += async (s,e) => await ChooseMaterials();
        data.Click += (s,e) => OpenData();
        check.Click += async (s,e) => {
            if (!ready) await Prepare();
            if (ready && !closeAfter) await Execute("--check --loaded", "检查环境");
        };
        replay.Click += async (s,e) => await Execute("--replay", "离线回放");
        play.Click += async (s,e) => await Execute("--launch", "启动练习");
        observe.Click += async (s,e) => await Execute("--simulate", "观察与录制");
        live.Click += async (s,e) => {
            var reply = MessageBox.Show(this,
                "请确认已用本程序启动离线练习，狼已透明，敌人武器已标紫，游戏键位与说明一致。\n\n" +
                "确认后，程序会在前台交战时发送真实键鼠输入、录制画面并更新个人经验。切出游戏时暂停操作。\n\n现在开始实战训练吗？",
                "确认实战控制", MessageBoxButtons.OKCancel, MessageBoxIcon.Warning, MessageBoxDefaultButton.Button2);
            if (reply == DialogResult.OK) await Execute("--live", "实战训练");
        };
        stop.Click += async (s,e) => await RequestStop();
        FormClosing += OnClosing;
    }

    void SetBusy(bool isBusy, bool recording)
    {
        busy = isBusy;
        watching = recording;
        browse.Enabled = !busy;
        materials.Enabled = !busy && !local && game != null;
        check.Enabled = !busy && game != null;
        play.Enabled = observe.Enabled = live.Enabled = !busy && ready && game != null;
        bool needGame = !busy && game == null;
        browse.BackColor = needGame ? Green : Color.White;
        browse.ForeColor = needGame ? Color.White : Ink;
        materials.BackColor = Color.White;
        materials.ForeColor = Ink;
        browse.FlatAppearance.MouseOverBackColor = needGame ? ControlPaint.Light(Green, .10f) : Snow;
        materials.FlatAppearance.MouseOverBackColor = Snow;
        play.BackColor = play.Enabled ? Green : Snow;
        play.FlatAppearance.BorderSize = play.Enabled ? 0 : 1;
        observe.BackColor = observe.Enabled ? Color.White : Snow;
        live.BackColor = live.Enabled ? Color.White : Snow;
        check.BackColor = check.Enabled ? Ink : Snow;
        replay.Enabled = !busy;
        stop.Enabled = recording && !stopping;
        stop.ForeColor = recording ? Rust : Sub;
    }
    void Append(string text)
    {
        if (log.TextLength > 64000) log.Text = log.Text.Substring(log.TextLength - 36000);
        log.AppendText(text + Environment.NewLine);
        log.SelectionStart = log.TextLength;
        log.ScrollToCaret();
    }
    void SetGame(string directory)
    {
        ready = false;
        source = null;
        game = directory;
        path.Text = directory == null ? "没有找到游戏，请选择 sekiro.exe" : Path.Combine(directory,"sekiro.exe");
        SetBusy(false, false);
        source = null;
        status.Text = directory == null ? "未找到游戏，可离线回放" : "等待检查练习环境";
    }
    async Task Locate()
    {
        string found = null;
        try
        {
            int code = await Run("--locate", line => found = line);
            SetGame(code == 0 ? found : null);
        }
        catch (Exception err) { SetGame(null); Append(err.Message); }
        if (closeAfter) Close();
        else if (game != null) await Prepare();
    }
    async Task Browse()
    {
        using (var d = new OpenFileDialog { Title = "选择 Steam 版只狼 1.06", Filter = "Sekiro|sekiro.exe",
                                             CheckFileExists = true, Multiselect = false, RestoreDirectory = true })
        {
            if (d.ShowDialog(this) == DialogResult.OK &&
                String.Equals(Path.GetFileName(d.FileName), "sekiro.exe", StringComparison.OrdinalIgnoreCase))
            {
                SetGame(Path.GetDirectoryName(d.FileName));
                await Prepare();
            }
        }
    }
    async Task ChooseMaterials()
    {
        if (busy || game == null || local) return;
        using (var d = new FolderBrowserDialog {
            Description = "选择 1.06 素材目录、R3 Local 目录，或存放原名 Local ZIP 的文件夹",
            ShowNewFolderButton = false })
        {
            if (d.ShowDialog(this) != DialogResult.OK) return;
            source = d.SelectedPath;
        }
        await Prepare();
    }
    async Task Prepare()
    {
        if (busy || game == null) return;
        ready = false;
        SetBusy(true, false);
        status.ForeColor = Green;
        status.Text = "正在准备练习环境…";
        try
        {
            int code = await Run("--prepare", Append);
            if (code == 14 && !closeAfter)
            {
                var reply = MessageBox.Show(this,
                    "需要 Yabber 1.3.1 中的 SoulsFormats.dll。是否从上游 GitHub 下载约 225 KiB 并核对校验值？\n\n" +
                    "只读取工具库，不上传游戏文件。也可取消，把原版 Yabber.1.3.1.zip 放进素材目录后重试。",
                    "本机生成工具", MessageBoxButtons.YesNo, MessageBoxIcon.Question, MessageBoxDefaultButton.Button2);
                if (reply == DialogResult.Yes) code = await Run("--prepare --fetch-tool", Append);
            }
            ready = code == 0;
            status.ForeColor = ready ? Green : Rust;
            status.Text = ready ? "可以启动练习，控制未开启" : "未就绪，请查看运行记录";
        }
        catch (Exception err) { Append(err.Message); status.Text = "准备失败，可离线回放"; }
        finally
        {
            SetBusy(false, false);
            if (closeAfter) Close();
        }
    }
    void OpenData()
    {
        try
        {
            string p = Environment.GetEnvironmentVariable("AIFORSEKIRO_DATA");
            if (String.IsNullOrEmpty(p))
                p = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "AiforSekiro", "R3");
            if (!Path.IsPathRooted(p)) throw new IOException("个人目录必须为绝对路径。");
            p = Path.GetFullPath(p).TrimEnd('\\', '/') + "\\";
            if (p.Equals(Path.GetPathRoot(p), StringComparison.OrdinalIgnoreCase) ||
                p.StartsWith(Root, StringComparison.OrdinalIgnoreCase) ||
                Root.StartsWith(p, StringComparison.OrdinalIgnoreCase) ||
                (game != null && (p.StartsWith(game + "\\", StringComparison.OrdinalIgnoreCase) ||
                                  (game + "\\").StartsWith(p, StringComparison.OrdinalIgnoreCase))))
                throw new IOException("个人目录必须独立于程序和游戏目录。");
            Directory.CreateDirectory(p);
            Process.Start(new ProcessStartInfo("explorer.exe", "\"" + Path.GetFullPath(p) + "\"") { UseShellExecute = false });
        }
        catch (Exception err) { Append(err.Message); }
    }
    async Task<int> Run(string mode, Action<string> line)
    {
        if (!File.Exists(Runtime)) throw new FileNotFoundException("找不到内置 Python，请完整解压 Windows 整包。");
        var start = new ProcessStartInfo(Runtime, "-I -B -u -X utf8 -m portable.player " + mode) {
            UseShellExecute = false, CreateNoWindow = true, WorkingDirectory = App,
            RedirectStandardOutput = true, RedirectStandardError = true,
            StandardOutputEncoding = Encoding.UTF8, StandardErrorEncoding = Encoding.UTF8 };
        if (game != null) start.EnvironmentVariables["SEKIRO_GAME_DIR"] = game;
        start.EnvironmentVariables.Remove("AIFORSEKIRO_SOURCE");
        if (source != null && mode.StartsWith("--prepare", StringComparison.Ordinal))
            start.EnvironmentVariables["AIFORSEKIRO_SOURCE"] = source;
        using (var p = new Process { StartInfo = start })
        {
            DataReceivedEventHandler output = (s, e) => {
                if (e.Data != null && !IsDisposed && IsHandleCreated)
                    BeginInvoke(new Action(() => line(e.Data)));
            };
            p.OutputDataReceived += output;
            p.ErrorDataReceived += output;
            p.Start();
            p.BeginOutputReadLine();
            p.BeginErrorReadLine();
            await Task.Run(() => p.WaitForExit());
            return p.ExitCode;
        }
    }
    async Task Execute(string mode, string label)
    {
        if (busy) return;
        session++;
        bool recording = mode == "--live" || mode == "--simulate";
        SetBusy(true, recording);
        status.ForeColor = mode == "--live" ? Rust : Green;
        status.Text = label + "进行中";
        Append("\r\n——  " + label + "  ——");
        try
        {
            int code = await Run(mode, Append);
            if (code != 0 && mode != "--replay") ready = false;
            status.ForeColor = code == 0 ? Green : Rust;
            status.Text = code == 0 ? label + "已结束" : "未完成，请查看运行记录";
        }
        catch (Exception err) { Append(err.Message); status.Text = "未能启动，请检查解压目录"; }
        finally
        {
            stopping = false;
            SetBusy(false, false);
            if (closeAfter) Close();
        }
    }
    async Task RequestStop()
    {
        if (stopping || !watching) return;
        stopping = true;
        int owner = session;
        stop.Enabled = false;
        status.Text = "请求停止并等待复盘";
        try
        {
            // The initial file checks can take longer than the first click on Stop.
            string last = null;
            for (int attempt = 0; attempt < 24 && watching && session == owner; attempt++)
            {
                int code = await Run("--stop", line => last = line);
                if (session != owner || IsDisposed) return;
                if (code == 0 || !watching) { if (last != null) Append(last); return; }
                await Task.Delay(400);
            }
            if (watching && last != null) Append(last);
        }
        catch (Exception err) { Append(err.Message); }
        if (watching && session == owner)
        {
            stopping = false;
            stop.Enabled = true;
            status.Text = "停止未完成，请重试";
            closeAfter = false;
        }
    }
    async void OnClosing(object sender, FormClosingEventArgs e)
    {
        if (!busy) return;
        e.Cancel = true;
        if (watching && !stopping)
        {
            closeAfter = true;
            await RequestStop();
        }
        else closeAfter = true;
    }

    [STAThread]
    static void Main()
    {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        Application.Run(new Launcher());
    }
}
