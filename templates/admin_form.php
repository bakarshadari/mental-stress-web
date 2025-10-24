<?php
session_start();

// Check if user is logged in and is admin
if (!isset($_SESSION['role']) || $_SESSION['role'] !== 'Admin') {
    echo "<h3 style='color:red'>Access Denied. This page is for Admin only.</h3>";
    exit();
}
?>

<!DOCTYPE html>
<html>
<head>
    <title>Admin Panel</title>
    <link rel="stylesheet" href="style.css"> <!-- Optional: your CSS -->
</head>
<body>

<div class="container">
    <h2>Admin Dashboard</h2>

    <!-- Admin-only Form -->
    <form action="admin_action.php" method="post">
        <div class="form-group">
            <label for="report_type">Choose Report Type</label>
            <select name="report_type" id="report_type" class="form-control" required>
                <option value="visitors">Visitors Report</option>
                <option value="uploads">File Upload Report</option>
                <option value="activity">User Activity</option>
            </select>
        </div>
        <button type="submit" class="btn btn-primary">Generate Report</button>
    </form>
</div>

</body>
</html>
