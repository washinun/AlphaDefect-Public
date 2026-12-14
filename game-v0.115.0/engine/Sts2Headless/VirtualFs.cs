namespace Sts2Headless;

/// <summary>
/// Godot 路径到本地磁盘的映射：res:// 指向从 pck 提取出的资源目录，user:// 指向训练专用的数据目录（不碰玩家存档）。
/// </summary>
public static class VirtualFs
{
    public static string ResDir => Path.Combine(GameAssemblies.Dir, "res");
    public static string UserDir { get; } = ResolveUserDir();

    static string ResolveUserDir()
    {
        var env = Environment.GetEnvironmentVariable("STS2_USER_DIR");
        if (!string.IsNullOrWhiteSpace(env)) return env;
        return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), ".local", "share", "sls2", "user");
    }

    public static string Map(string path)
    {
        if (path.StartsWith("res://", StringComparison.Ordinal))
        {
            var rel = path["res://".Length..].TrimStart('/', '\\').Replace('/', Path.DirectorySeparatorChar);
            return Path.Combine(ResDir, rel);
        }
        if (path.StartsWith("user://", StringComparison.Ordinal))
        {
            var rel = path["user://".Length..].TrimStart('/', '\\').Replace('/', Path.DirectorySeparatorChar);
            return Path.Combine(UserDir, rel);
        }
        return path;
    }
}
