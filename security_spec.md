# Firestore Security Specification — Academic Hebrew Scholar v3.3

## 1. Data Invariants
1. **User Isolation (PII & Private Workspace)**: A user document at `/users/{userId}` can only be read, created, or updated by the authenticated, email-verified user whose `request.auth.uid == userId`. No blanket reads or list queries on `/users`.
2. **Project Ownership**: Every project at `/users/{userId}/projects/{projectId}` must carry `ownerId == request.auth.uid == userId`, valid IDs matching `^[a-zA-Z0-9_\-]+$`, bounded field sizes, and server timestamps (`createdAt == request.time`, `updatedAt == request.time`).
3. **Subcollection Master Gate**: Every glyph (`/glyphs/{glyphId}`) and textual witness (`/witnesses/{witnessId}`) must belong to an existing parent project owned by `request.auth.uid`, verified via `exists()`/`get()` on the parent project document.
4. **Immutability**: `ownerId`, `projectId`, and `createdAt` can never be mutated on update.
5. **Bounded Payloads**: All strings and arrays have explicit `.size()` caps to prevent Denial-of-Wallet and oversized documents.

## 2. Dirty Dozen Adversarial Payloads (Must All Return PERMISSION_DENIED)
1. **Unauthenticated read** of `/users/alice/projects/proj1`.
2. **Unverified email write** (`email_verified: false`) to `/users/alice/projects/proj1`.
3. **Cross-user read (PII leak)** by `bob` on `/users/alice`.
4. **Identity spoofing on create**: `bob` creating `/users/bob/projects/p1` with `ownerId: "alice"`.
5. **Shadow field injection on create**: creating a project with extra field `isAdmin: true`.
6. **Shadow field injection on update**: updating a project with extra field `role: "admin"`.
7. **Immutable field tampering**: updating `createdAt` or `ownerId` on an existing project.
8. **Client-forged timestamp**: creating or updating a project with a client-supplied past/future timestamp instead of `request.time`.
9. **ID poisoning**: creating a document with a 200-character or special-character document ID (`../admin`).
10. **Oversized string / Denial of Wallet**: submitting a 100KB `title` or 500KB `cropDataUrl` on a glyph.
11. **Orphaned subcollection write**: creating `/users/alice/projects/nonexistent/glyphs/g1` where parent project does not exist.
12. **Unbounded array / invalid type poisoning**: updating `zones` to a string or an array with > 40 elements.
