class App:
    def __init__(self):
        self.name = "My Application"

    def run(self):
        print(f"Running {self.name}")

if __name__ == "__main__":
    app = App()
    app.run()