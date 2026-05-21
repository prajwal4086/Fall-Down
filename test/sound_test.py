import winsound

print("1 = Soft Warning")
print("2 = Medium Alarm")
print("3 = Emergency Alarm")

choice = input("Enter choice: ")

if choice == "1":

    winsound.Beep(1000, 500)

elif choice == "2":

    winsound.Beep(1500, 700)

elif choice == "3":

    winsound.Beep(2500, 1000)

else:

    print("Invalid choice")