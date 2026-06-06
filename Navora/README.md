# Navora - Algorithm Evolution Engine

A full-stack web application for the Navora Algorithm Evolution Engine with user authentication and dashboard.

## Project Structure

```
Navora/
├── backend/                 # Node.js/Express backend
│   ├── server.js           # Main server file
│   ├── package.json        # Dependencies and scripts
│   └── .env                # Environment variables
├── frontend/               # Frontend files
│   ├── index.html          # Landing page
│   ├── pages/              # HTML pages
│   │   ├── login.html      # Login page
│   │   ├── register.html   # Registration page
│   │   └── dashboard.html  # User dashboard
│   └── assets/             # Static assets (logo, background)
│       ├── logo.png        # Navora logo
│       └── bg1.png         # Background image
└── README.md               # This file
```

## Features

- **Landing Page**: Beautiful hero section with algorithm evolution concept
- **User Authentication**: 
  - Registration with email verification
  - Secure login with JWT tokens
  - Password hashing with bcrypt
- **Protected Routes**: Dashboard accessible only to authenticated users
- **Responsive Design**: Works on mobile and desktop
- **Modern UI**: Dark theme with accent colors matching the Navora brand

## Setup Instructions

### Prerequisites

- Node.js (v14 or higher)
- npm (Node Package Manager)

### Backend Setup

1. Navigate to the backend directory:
   ```bash
   cd backend
   ```

2. Install dependencies:
   ```bash
   npm install
   ```

3. Create a `.env` file (if not already created):
   ```bash
   cp .env.example .env   # If you have an example
   # Or create manually:
   echo "PORT=5000
JWT_SECRET=your-super-secret-key-change-in-production
DB_PATH=./navora.db" > .env
   ```

4. Start the server:
   ```bash
   node server.js
   ```
   The backend will run on `http://localhost:5000`

### Frontend Setup

The frontend is pure HTML/CSS/JavaScript and doesn't require a build step.

1. Open `frontend/index.html` in your browser to view the landing page
2. The login and registration pages are in `frontend/pages/`
3. The dashboard is accessible after login at `frontend/pages/dashboard.html`

### API Endpoints

- `POST /api/register` - Register a new user
- `POST /api/login` - Login user
- `GET /api/dashboard` - Protected route example (requires JWT token)

## Environment Variables

Create a `.env` file in the backend directory with:

```
PORT=5000
JWT_SECRET=your-super-secret-key-change-in-production
DB_PATH=./navora.db
```

## Security Notes

- In production, use a strong, randomly generated JWT secret
- Consider using HTTPS in production
- Implement rate limiting on auth endpoints
- Add email verification for registration
- Use HTTP-only cookies for token storage in production

## Future Improvements

- Connect to actual SQLite database for persistent storage
- Add password reset functionality
- Implement email verification
- Add refresh token mechanism
- Enhance dashboard with real data from evolution runs
- Add algorithm visualization components
- Implement role-based access control

## Browser Support

- Chrome (latest)
- Firefox (latest)
- Safari (latest)
- Edge (latest)

## License

MIT