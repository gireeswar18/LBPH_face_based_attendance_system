from openpyxl import Workbook, load_workbook
from datetime import datetime
import os

def mark_attendace(name):
    file_path = "attendance.xlsx"
    curr_date = datetime.now().strftime("%Y-%m-%d")
    curr_time = datetime.now().strftime("%H:%M:%S")

    if not os.path.exists(file_path):
        wb = Workbook()
        ws = wb.active
        ws.append(['Name', 'Date', 'Time'])
        wb.save(file_path)

    wb = load_workbook(file_path)
    ws = wb.active

    for row in ws.iter_rows(values_only=True):
        if row[0] == name and row[1] == curr_date:
            print("Attendance already marked!")
            return

    ws.append([name, curr_date, curr_time])
    wb.save(file_path)

    print(f"Attendance marked for {name}")