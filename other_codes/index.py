#PYTHON PROGRAM

import mysql.connector as sql
import datetime as dt
import time

# ================= DATABASE CONNECTION =================
conn = sql.connect(
    host='localhost',
    user='root',
    password='janath',
    database='employees'
)
cur = conn.cursor()

print('''================== WELCOME TO EMPLOYEE MANAGEMENT SYSTEM ==================''')
print(dt.datetime.now())

print('1. REGISTER')
print('2. LOGIN')
n = int(input('Enter your choice: '))

# ---------------- REGISTER ----------------
if n == 1:
    name = input('Enter a username: ')
    password = input('Enter a 4-DIGIT password: ')
    V_SQLInsert = "INSERT INTO log_id (user_id, password) VALUES (%s, %s)"
    cur.execute(V_SQLInsert, (name, password))
    conn.commit()
    print('User created successfully')

# ---------------- LOGIN ----------------
elif n == 2:
    name = input("Enter your username: ")
    password = input("Enter your 4-digit password: ")

    V_Sql_Sel = "SELECT * FROM log_id WHERE user_id=%s AND password=%s"
    cur.execute(V_Sql_Sel, (name, password))

    if not cur.fetchall():
        print("Invalid username or password")
        exit()
    else:
        print("Login successfully")
        print("\nLoading Menu...\n")
else:
    print("Invalid choice!")
    exit()

# ================= MAIN MENU =================
def menu():
    print("\t\t\t", time.ctime())
    print("EMPLOYEE MANAGEMENT SYSTEM")

    while True:
        print("\n1. Employees registration")
        print("2. Employees details")
        print("3. Update salary")
        print("4. Employees list")
        print("5. Employees count")
        print("6. Work experience entry")
        print("7. Know your salary")
        print("8. Exit")

        choice = int(input("Enter your choice: "))

        if choice == 1:
            register()
        elif choice == 2:
            details()
        elif choice == 3:
            update_salary()
        elif choice == 4:
            employee_list()
        elif choice == 5:
            employee_count()
        elif choice == 6:
            work_experience()
        elif choice == 7:
            salary_check()
        elif choice == 8:
            print("Exiting...")
            break
        else:
            print("Invalid option. Try again.")

# ================= FUNCTIONS =================

def register():
    print("\n--- Employee Registration ---")
    v_em_no = int(input("Enter employee ID: "))
    v_em_name = input("Enter name: ")
    v_em_dept = input("Enter department: ")
    v_em_salary = float(input("Enter salary: "))
    v_em_age = int(input("Enter age: "))

    sql_insert = """INSERT INTO office 
                    (emp_id, emp_name, emp_dept, emp_salary, emp_age)
                    VALUES (%s, %s, %s, %s, %s)"""
    data = (v_em_no, v_em_name, v_em_dept, v_em_salary, v_em_age)

    cur.execute(sql_insert, data)
    conn.commit()

    print("Employee Registered Successfully")

def details():
    print("\n--- Employee Details ---")
    cur.execute("SELECT * FROM office")
    rows = cur.fetchall()

    if rows:
        for row in rows:
            print(row)
    else:
        print("No employee records found.")

def update_salary():
    print("\n--- Update Salary ---")
    name = input("Enter employee name: ")

    sql_update = "UPDATE office SET emp_salary = emp_salary * 1.10 WHERE emp_name = %s"
    cur.execute(sql_update, (name,))
    conn.commit()

    print("Salary updated successfully")

def employee_list():
    print("\n--- Employee List ---")
    cur.execute("SELECT emp_name FROM office ORDER BY emp_name ASC")
    rows = cur.fetchall()

    for r in rows:
        print(r[0])

    print(f"Total employees: {len(rows)}")

def employee_count():
    cur.execute("SELECT COUNT(*) FROM office")
    count = cur.fetchone()[0]
    print(f"Number of employees: {count}")

def salary_check():
    print("\n--- Salary Check ---")
    name = input("Enter employee name: ")

    sql = "SELECT emp_salary FROM office WHERE emp_name = %s"
    cur.execute(sql, (name,))
    result = cur.fetchone()

    if result:
        print(f"{name}'s salary is: {result[0]}")
    else:
        print("Employee not found")

def work_experience():
    print("\n--- Work Experience Entry ---")
    v_em_no = int(input("Enter employee ID: "))
    v_em_name = input("Enter employee name: ")
    v_em_dept = input("Enter department: ")
    v_em_perform = input("Performance: ")
    v_em_work = int(input("Work experience (years): "))

    sql_insert = """INSERT INTO em_performance
                    (emp_id, emp_name, emp_dept, performance, work_experience)
                    VALUES (%s, %s, %s, %s, %s)"""

    data = (v_em_no, v_em_name, v_em_dept, v_em_perform, v_em_work)

    cur.execute(sql_insert, data)
    conn.commit()
    print("Performance added successfully")

# ================= RUN THE MENU =================
menu()




