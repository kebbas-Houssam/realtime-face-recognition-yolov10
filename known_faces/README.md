# known_faces/

This folder holds the reference photos of the people the system should recognise.
**Its content is git-ignored**: faces are biometric (personal) data and must never be committed.

## Add a person

Create one sub-folder per person; the folder name is the label shown on screen.
Put one or more clear, front-facing photos of that person inside (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`).

```
known_faces/
├── Alice/
│   ├── 1.jpg
│   └── 2.jpg
└── Bob/
    └── photo.png
```

- Each photo should contain exactly one face (only the first face found is used).
- Several photos per person (different angles and lighting) make matching more robust.
- Only add photos of people who have given their consent.
